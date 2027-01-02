import pathlib

import pytest
import torch
from torch.utils.cpp_extension import load_inline

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FLASHINFER_INCLUDE = str(_REPO_ROOT / "include")
_SPDLOG_INCLUDE = str(_REPO_ROOT / "3rdparty" / "spdlog" / "include")
_CUDA_FLAGS = [
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "--expt-relaxed-constexpr",
]

_CPP_SOURCE = r"""
std::vector<torch::Tensor> run_lamport_allreduce_norm(
    torch::Tensor rank0_in,
    torch::Tensor rank1_in,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps,
    bool push_mode,
    int64_t iters);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <vector>

#include <flashinfer/comm/trtllm_allreduce.cuh>

namespace {

template <typename T, bool PushMode>
std::vector<torch::Tensor> run_lamport_impl(
    torch::Tensor rank0_in,
    torch::Tensor rank1_in,
    torch::Tensor residual,
    torch::Tensor weight,
    float eps,
    int64_t iters) {
  using namespace flashinfer::trtllm_allreduce;
  TORCH_CHECK(rank0_in.dim() == 2 && rank1_in.sizes() == rank0_in.sizes(), "expected 2D inputs");
  TORCH_CHECK(residual.sizes() == rank0_in.sizes(), "residual shape mismatch");
  int64_t token_num = rank0_in.size(0);
  int64_t hidden = rank0_in.size(1);
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == hidden, "weight shape mismatch");

  int64_t elts_total = token_num * hidden;
  int64_t guard_elts = 64;
  auto opts = rank0_in.options();

  // Allocate guarded output & intermediate buffers to detect any tail-thread OOB writes.
  torch::Tensor out0_full = torch::full({elts_total + guard_elts}, -7.0f, opts);
  torch::Tensor out1_full = torch::full({elts_total + guard_elts}, -7.0f, opts);
  torch::Tensor inter0_full = torch::full({elts_total + guard_elts}, -11.0f, opts);
  torch::Tensor inter1_full = torch::full({elts_total + guard_elts}, -11.0f, opts);

  int64_t lamport_elts = (PushMode ? 2 : 1) * elts_total;
  size_t lamport_bytes = static_cast<size_t>(lamport_elts) * sizeof(T);

  cudaStream_t streams[2];
  void* lamport_bufs[2][3];
  for (int r = 0; r < 2; ++r) {
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    for (int b = 0; b < 3; ++b) {
      C10_CUDA_CHECK(cudaMalloc(&lamport_bufs[r][b], lamport_bytes));
    }
    lamportInitializeAll<T>(
        lamport_bufs[r][0], lamport_bufs[r][1], lamport_bufs[r][2], lamport_bytes, streams[r]);
  }

  torch::Tensor in_bufs[2] = {rank0_in.contiguous(), rank1_in.contiguous()};
  torch::Tensor res_contig = residual.contiguous();
  torch::Tensor w_contig = weight.contiguous();
  torch::Tensor out_bufs[2] = {out0_full, out1_full};
  torch::Tensor inter_bufs[2] = {inter0_full, inter1_full};

  cudaError_t launch_err = cudaSuccess;
  for (int64_t it = 1; it <= iters; ++it) {
    for (int r = 0; r < 2; ++r) {
      AllReduceParams<T> p{};
      p.elts_total = static_cast<size_t>(elts_total);
      p.ranks_per_node = 2;
      p.local_rank = r;
      p.barrier_flag = static_cast<uint32_t>(it);
      p.local_input_buffer_ptr = in_bufs[r].data_ptr();
      p.local_output_buffer_ptr = out_bufs[r].data_ptr();
      p.fusion_params.hidden_size = static_cast<int>(hidden);
      p.fusion_params.eps = eps;
      p.fusion_params.residual_buffer = res_contig.data_ptr();
      p.fusion_params.intermediate_buffer = inter_bufs[r].data_ptr();
      p.fusion_params.weight_buffer = w_contig.data_ptr();
      for (int b = 0; b < 3; ++b) {
        for (int k = 0; k < 2; ++k) {
          p.fusion_params.lamport_peer_comm_buffer_ptrs[k + b * MAX_RANKS_PER_NODE] =
              lamport_bufs[k][b];
        }
      }
      launch_err =
          reduce_fusion::lamport_style_one_shot_all_reduce_norm_kernel_launcher<T, 2, false, true,
                                                                                PushMode>(
              p, false, streams[r]);
      if (launch_err != cudaSuccess) break;
    }
    if (launch_err != cudaSuccess) break;
  }

  for (int r = 0; r < 2; ++r) {
    C10_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
    for (int b = 0; b < 3; ++b) {
      C10_CUDA_CHECK(cudaFree(lamport_bufs[r][b]));
    }
    C10_CUDA_CHECK(cudaStreamDestroy(streams[r]));
  }
  C10_CUDA_CHECK(launch_err);

  return {
      out0_full.narrow(0, 0, elts_total).view({token_num, hidden}),
      out1_full.narrow(0, 0, elts_total).view({token_num, hidden}),
      out0_full.narrow(0, elts_total, guard_elts),
      inter0_full.narrow(0, elts_total, guard_elts),
  };
}

}  // namespace

std::vector<torch::Tensor> run_lamport_allreduce_norm(
    torch::Tensor rank0_in,
    torch::Tensor rank1_in,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps,
    bool push_mode,
    int64_t iters) {
  if (rank0_in.scalar_type() == torch::kFloat16) {
    return push_mode ? run_lamport_impl<half, true>(
                           rank0_in, rank1_in, residual, weight, static_cast<float>(eps), iters)
                     : run_lamport_impl<half, false>(
                           rank0_in, rank1_in, residual, weight, static_cast<float>(eps), iters);
  }
  TORCH_CHECK(rank0_in.scalar_type() == torch::kBFloat16, "expected fp16 or bf16");
  return push_mode
             ? run_lamport_impl<__nv_bfloat16, true>(
                   rank0_in, rank1_in, residual, weight, static_cast<float>(eps), iters)
             : run_lamport_impl<__nv_bfloat16, false>(
                   rank0_in, rank1_in, residual, weight, static_cast<float>(eps), iters);
}
"""


@pytest.fixture(scope="module")
def lamport_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        pytest.skip("Lamport cluster allreduce norm kernel requires SM90+")
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    return load_inline(
        name="test_trtllm_allreduce_lamport",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE, _SPDLOG_INCLUDE],
        extra_cuda_cflags=[*_CUDA_FLAGS, gencode],
        functions=["run_lamport_allreduce_norm"],
        verbose=False,
    )


def _ref_allreduce_rmsnorm(rank0_in, rank1_in, residual, weight, eps):
    inter = (rank0_in.float() + rank1_in.float()).to(rank0_in.dtype).float()
    inter = (inter + residual.float()).to(rank0_in.dtype).float()
    rms = torch.rsqrt(inter.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (inter * rms * weight.float()).to(rank0_in.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("push_mode", [True, False])
def test_lamport_allreduce_norm_negative_zero_does_not_deadlock(
    lamport_module, dtype, push_mode
):
    """Regression test for #11716: -0.0 input elements must be scrubbed before
    volatile peer stores so peers do not spin forever on the -0.0 sentinel."""
    hidden = 4096
    eps = 1e-5
    neg_zero_bits = torch.full((2, hidden), -0x8000, dtype=torch.int16, device="cuda")
    rank0_in = neg_zero_bits.view(dtype).clone()
    rank0_in[:, 1::2] = 0.5
    rank1_in = neg_zero_bits.view(dtype).clone()
    rank1_in[:, 0::2] = -0.25
    residual = torch.linspace(-0.5, 0.5, 2 * hidden, device="cuda", dtype=dtype).view(
        2, hidden
    )
    weight = torch.linspace(0.5, 1.5, hidden, device="cuda", dtype=dtype)

    out0, out1, out_guard, inter_guard = lamport_module.run_lamport_allreduce_norm(
        rank0_in, rank1_in, residual, weight, eps, push_mode, 4
    )
    ref = _ref_allreduce_rmsnorm(rank0_in, rank1_in, residual, weight, eps)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out0, ref, atol=atol, rtol=atol)
    torch.testing.assert_close(out1, ref, atol=atol, rtol=atol)
    assert bool((out_guard == -7.0).all())
    assert bool((inter_guard == -11.0).all())


@pytest.mark.parametrize("token_num", [1, 3])
@pytest.mark.parametrize("hidden", [1152, 4352, 4608, 7936])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_lamport_allreduce_norm_unaligned_cluster_and_tail_threads(
    lamport_module, token_num, hidden, dtype
):
    """Regression test for #11719: hidden=4608 (Gemma-2 27B, 18 warps/token) and
    hidden=1152 (Gemma-3 1B, tail threads 144..159) must align block offsets to 16B,
    cover all elements without dropping warps, and avoid OOB tail writes."""
    torch.manual_seed(42)
    eps = 1e-5
    rank0_in = torch.randn(token_num, hidden, device="cuda", dtype=dtype) * 0.25
    rank1_in = torch.randn(token_num, hidden, device="cuda", dtype=dtype) * 0.25
    residual = torch.randn(token_num, hidden, device="cuda", dtype=dtype) * 0.25
    weight = torch.linspace(0.5, 1.5, hidden, device="cuda", dtype=dtype)

    out0, out1, out_guard, inter_guard = lamport_module.run_lamport_allreduce_norm(
        rank0_in, rank1_in, residual, weight, eps, True, 4
    )
    ref = _ref_allreduce_rmsnorm(rank0_in, rank1_in, residual, weight, eps)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out0, ref, atol=atol, rtol=atol)
    torch.testing.assert_close(out1, ref, atol=atol, rtol=atol)
    assert bool((out_guard == -7.0).all())
    assert bool((inter_guard == -11.0).all())
