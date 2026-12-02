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
]

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="the fused RMSNorm kernels are exercised with bf16/fp16, which need Ampere or newer",
)

# The two fused RMSNorm kernels in trtllm_allreduce.cuh run per row and need no inter-GPU
# communication: the pre/post kernel is self-contained, and the one-shot prenorm kernel is
# launched with two aliased peer buffers and pre-satisfied barrier flags. That makes the
# rollback (deadlock) and wrong-value shapes from #10290 testable on a single GPU.
_CPP_SOURCE = r"""
void run_prepost(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                 torch::Tensor weight_pre, torch::Tensor weight, torch::Tensor intermediate,
                 torch::Tensor output, int64_t hidden, bool has_residual);
void run_prenorm(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                 torch::Tensor weight_pre, torch::Tensor weight, torch::Tensor shared,
                 torch::Tensor barrier_ready, torch::Tensor barrier_wait,
                 torch::Tensor intermediate, torch::Tensor output, int64_t hidden);
void run_oneshot(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                 torch::Tensor weight, torch::Tensor shared, torch::Tensor barrier_ready,
                 torch::Tensor barrier_wait, torch::Tensor intermediate, torch::Tensor output,
                 int64_t hidden);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <flashinfer/comm/trtllm_allreduce.cuh>

using namespace flashinfer::trtllm_allreduce;

namespace {

constexpr float kEps = 1e-6f;
// The one-shot prenorm kernel runs with two aliased peer buffers, so its single-GPU sum is
// input + input, matching the reference below.
constexpr int kRanksPerNode = 2;

template <typename T>
void run_prepost_typed(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                       torch::Tensor weight_pre, torch::Tensor weight,
                       torch::Tensor intermediate, torch::Tensor output, int64_t hidden,
                       bool has_residual) {
  AllReduceParams<T> params{};
  params.elts_total = static_cast<size_t>(input.numel());
  params.elts_per_rank = params.elts_total;
  params.ranks_per_node = 1;
  params.local_rank = 0;
  params.barrier_flag = 1;
  params.local_input_buffer_ptr = input.data_ptr();
  params.local_output_buffer_ptr = output.data_ptr();
  params.fusion_params.hidden_size = static_cast<int>(hidden);
  params.fusion_params.eps = kEps;
  params.fusion_params.bias_buffer = bias.data_ptr();
  params.fusion_params.residual_buffer = has_residual ? residual.data_ptr() : nullptr;
  params.fusion_params.weight_buffer = weight.data_ptr();
  params.fusion_params.weight_buffer_pre_residual_norm = weight_pre.data_ptr();
  params.fusion_params.intermediate_buffer = intermediate.data_ptr();

  auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t err;
  if (has_residual) {
    err = reduce_fusion::rms_norm_kernel_launcher<T, true, true, true>(
        params, AllReduceFusionOp::RESIDUAL_RMS_PREPOST_NORM, false, stream);
  } else {
    err = reduce_fusion::rms_norm_kernel_launcher<T, true, false, true>(
        params, AllReduceFusionOp::RESIDUAL_RMS_PREPOST_NORM, false, stream);
  }
  TORCH_CHECK(err == cudaSuccess, "prepost launcher failed: ", cudaGetErrorString(err));
}

template <typename T>
void run_prenorm_typed(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                       torch::Tensor weight_pre, torch::Tensor weight, torch::Tensor shared,
                       torch::Tensor barrier_ready, torch::Tensor barrier_wait,
                       torch::Tensor intermediate, torch::Tensor output, int64_t hidden) {
  // The caller pre-fills one peer's barrier flag with the launched flag value so
  // block_barrier() returns immediately, and keeps both flag tensors alive until after the
  // kernel completes. Both peer comm buffers alias `shared`, so the kernel sees RPN copies of
  // the same row and sums them.
  AllReduceParams<T> params{};
  params.elts_total = static_cast<size_t>(input.numel());
  params.elts_per_rank = params.elts_total;
  params.ranks_per_node = kRanksPerNode;
  params.local_rank = 0;
  params.barrier_flag = 1;
  params.local_input_buffer_ptr = input.data_ptr();
  params.local_output_buffer_ptr = output.data_ptr();
  params.peer_comm_buffer_ptrs[0] = shared.data_ptr();
  params.peer_comm_buffer_ptrs[1] = shared.data_ptr();
  params.peer_barrier_ptrs_in[0] =
      reinterpret_cast<uint32_t*>(barrier_ready.data_ptr<int32_t>());
  params.peer_barrier_ptrs_in[1] =
      reinterpret_cast<uint32_t*>(barrier_wait.data_ptr<int32_t>());
  params.peer_barrier_ptrs_out[0] = params.peer_barrier_ptrs_in[0];
  params.peer_barrier_ptrs_out[1] = params.peer_barrier_ptrs_in[1];
  params.fusion_params.hidden_size = static_cast<int>(hidden);
  params.fusion_params.eps = kEps;
  params.fusion_params.bias_buffer = bias.data_ptr();
  params.fusion_params.residual_buffer = residual.data_ptr();
  params.fusion_params.weight_buffer = weight.data_ptr();
  params.fusion_params.weight_buffer_pre_residual_norm = weight_pre.data_ptr();
  params.fusion_params.intermediate_buffer = intermediate.data_ptr();

  auto err = reduce_fusion::one_shot_all_reduce_norm_kernel_launcher<T, kRanksPerNode, true,
                                                                    true>(
      params, AllReduceFusionOp::RESIDUAL_RMS_PREPOST_NORM, false,
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "prenorm launcher failed: ", cudaGetErrorString(err));
}

template <typename T>
void run_oneshot_typed(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                       torch::Tensor weight, torch::Tensor shared,
                       torch::Tensor barrier_ready, torch::Tensor barrier_wait,
                       torch::Tensor intermediate, torch::Tensor output, int64_t hidden) {
  AllReduceParams<T> params{};
  params.elts_total = static_cast<size_t>(input.numel());
  params.elts_per_rank = params.elts_total;
  params.ranks_per_node = kRanksPerNode;
  params.local_rank = 0;
  params.barrier_flag = 1;
  params.local_input_buffer_ptr = input.data_ptr();
  params.local_output_buffer_ptr = output.data_ptr();
  params.peer_comm_buffer_ptrs[0] = shared.data_ptr();
  params.peer_comm_buffer_ptrs[1] = shared.data_ptr();
  params.peer_barrier_ptrs_in[0] =
      reinterpret_cast<uint32_t*>(barrier_ready.data_ptr<int32_t>());
  params.peer_barrier_ptrs_in[1] =
      reinterpret_cast<uint32_t*>(barrier_wait.data_ptr<int32_t>());
  params.peer_barrier_ptrs_out[0] = params.peer_barrier_ptrs_in[0];
  params.peer_barrier_ptrs_out[1] = params.peer_barrier_ptrs_in[1];
  params.fusion_params.hidden_size = static_cast<int>(hidden);
  params.fusion_params.eps = kEps;
  params.fusion_params.bias_buffer = bias.data_ptr();
  params.fusion_params.residual_buffer = residual.data_ptr();
  params.fusion_params.weight_buffer = weight.data_ptr();
  params.fusion_params.intermediate_buffer = intermediate.data_ptr();

  auto err = reduce_fusion::one_shot_all_reduce_norm_kernel_launcher<T, kRanksPerNode, true,
                                                                    true>(
      params, AllReduceFusionOp::RESIDUAL_RMS_NORM, false,
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "oneshot launcher failed: ", cudaGetErrorString(err));
}

}  // namespace

void run_prepost(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                 torch::Tensor weight_pre, torch::Tensor weight, torch::Tensor intermediate,
                 torch::Tensor output, int64_t hidden, bool has_residual) {
  switch (input.scalar_type()) {
    case at::ScalarType::Float:
      return run_prepost_typed<float>(input, bias, residual, weight_pre, weight, intermediate,
                                      output, hidden, has_residual);
    case at::ScalarType::Half:
      return run_prepost_typed<__half>(input, bias, residual, weight_pre, weight, intermediate,
                                       output, hidden, has_residual);
    case at::ScalarType::BFloat16:
      return run_prepost_typed<__nv_bfloat16>(input, bias, residual, weight_pre, weight,
                                              intermediate, output, hidden, has_residual);
    default:
      TORCH_CHECK(false, "unsupported dtype for run_prepost");
  }
}

void run_prenorm(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                 torch::Tensor weight_pre, torch::Tensor weight, torch::Tensor shared,
                 torch::Tensor barrier_ready, torch::Tensor barrier_wait,
                 torch::Tensor intermediate, torch::Tensor output, int64_t hidden) {
  switch (input.scalar_type()) {
    case at::ScalarType::Float:
      return run_prenorm_typed<float>(input, bias, residual, weight_pre, weight, shared,
                                      barrier_ready, barrier_wait, intermediate, output, hidden);
    case at::ScalarType::Half:
      return run_prenorm_typed<__half>(input, bias, residual, weight_pre, weight, shared,
                                       barrier_ready, barrier_wait, intermediate, output, hidden);
    case at::ScalarType::BFloat16:
      return run_prenorm_typed<__nv_bfloat16>(input, bias, residual, weight_pre, weight, shared,
                                              barrier_ready, barrier_wait, intermediate, output,
                                              hidden);
    default:
      TORCH_CHECK(false, "unsupported dtype for run_prenorm");
  }
}

void run_oneshot(torch::Tensor input, torch::Tensor bias, torch::Tensor residual,
                 torch::Tensor weight, torch::Tensor shared, torch::Tensor barrier_ready,
                 torch::Tensor barrier_wait, torch::Tensor intermediate, torch::Tensor output,
                 int64_t hidden) {
  switch (input.scalar_type()) {
    case at::ScalarType::Float:
      return run_oneshot_typed<float>(input, bias, residual, weight, shared, barrier_ready,
                                      barrier_wait, intermediate, output, hidden);
    case at::ScalarType::Half:
      return run_oneshot_typed<__half>(input, bias, residual, weight, shared, barrier_ready,
                                       barrier_wait, intermediate, output, hidden);
    case at::ScalarType::BFloat16:
      return run_oneshot_typed<__nv_bfloat16>(input, bias, residual, weight, shared,
                                              barrier_ready, barrier_wait, intermediate, output,
                                              hidden);
    default:
      TORCH_CHECK(false, "unsupported dtype for run_oneshot");
  }
}
"""


@pytest.fixture(scope="module")
def norm_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    return load_inline(
        name="test_trtllm_allreduce_norm",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE, _SPDLOG_INCLUDE],
        extra_cuda_cflags=[*_CUDA_FLAGS, gencode],
        functions=["run_prepost", "run_prenorm", "run_oneshot"],
        verbose=False,
    )


def _q(tensor, dtype):
    """Round to the kernel's storage dtype and return float32, like each kernel store."""
    return tensor.to(dtype).float()


def _reference_prepost(x, bias, residual, weight_pre, weight, dtype, has_residual):
    """Mirror rms_pre_post_norm_kernel: pre-norm, residual add, post-norm, rounding through T."""
    hidden = x.shape[-1]
    xf = _q(x, dtype)
    xf = _q(xf + _q(bias, dtype)[None, :], dtype)
    acc_pre = (xf.double() ** 2).sum(dim=-1)
    denom_pre = torch.rsqrt(acc_pre / hidden + 1e-6)
    y = _q(xf * denom_pre[:, None] * _q(weight_pre, dtype)[None, :], dtype)
    if has_residual:
        y = _q(y + _q(residual, dtype), dtype)
    acc = (y.double() ** 2).sum(dim=-1)
    denom = torch.rsqrt(acc / hidden + 1e-6)
    out = _q(y * denom[:, None] * _q(weight, dtype)[None, :], dtype)
    return out, y


def _reference_prenorm(x, bias, residual, weight_pre, weight, dtype):
    """Mirror one_shot_prenorm_all_reduce_norm_kernel: peer sum, pre-norm, residual, post-norm."""
    hidden = x.shape[-1]
    xf = _q(x, dtype)
    xf = _q(xf + xf, dtype)
    xf = _q(xf + _q(bias, dtype)[None, :], dtype)
    acc_pre = (xf.double() ** 2).sum(dim=-1)
    denom_pre = torch.rsqrt(acc_pre / hidden + 1e-6)
    y = _q(xf * denom_pre[:, None] * _q(weight_pre, dtype)[None, :], dtype)
    y = _q(y + _q(residual, dtype), dtype)
    acc = (y.double() ** 2).sum(dim=-1)
    denom = torch.rsqrt(acc / hidden + 1e-6)
    out = _q(y * denom[:, None] * _q(weight, dtype)[None, :], dtype)
    return out, y


def _reference_oneshot(x, bias, residual, weight, dtype):
    """Mirror one_shot_all_reduce_norm_kernel: peer sum, bias, residual, post-norm."""
    hidden = x.shape[-1]
    xf = _q(x, dtype)
    xf = _q(xf + xf, dtype)
    xf = _q(xf + _q(bias, dtype)[None, :], dtype)
    y = _q(xf + _q(residual, dtype), dtype)
    acc = (y.double() ** 2).sum(dim=-1)
    denom = torch.rsqrt(acc / hidden + 1e-6)
    out = _q(y * denom[:, None] * _q(weight, dtype)[None, :], dtype)
    return out, y


def _tolerance(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-4, atol=1e-5)
    # bf16/fp16 stores round the result; the reduction order differs from the reference.
    return dict(rtol=2e-2, atol=2e-2)


def _run_case(norm_module, mode, dtype, hidden, tokens, has_residual):
    torch.manual_seed(0)
    input = torch.empty(tokens, hidden, device="cuda").uniform_(-1.0, 1.0).to(dtype)
    bias = torch.empty(hidden, device="cuda").uniform_(-1.0, 1.0).to(dtype)
    residual = torch.empty(tokens, hidden, device="cuda").uniform_(-1.0, 1.0).to(dtype)
    weight_pre = torch.empty(hidden, device="cuda").uniform_(-1.0, 1.0).to(dtype)
    weight = torch.empty(hidden, device="cuda").uniform_(-1.0, 1.0).to(dtype)
    intermediate = torch.empty(tokens, hidden, device="cuda", dtype=dtype)
    shared = torch.empty(tokens, hidden, device="cuda", dtype=dtype)
    output = torch.empty(tokens, hidden, device="cuda", dtype=dtype)
    # One peer's barrier flag arrives pre-satisfied, so the one-shot kernel's block_barrier()
    # returns; the other stays zero. Both outlive the launch.
    barrier_ready = torch.ones(512, device="cuda", dtype=torch.int32)
    barrier_wait = torch.zeros(512, device="cuda", dtype=torch.int32)

    if mode == "prepost":
        # The pre/post kernel reads its input from the intermediate buffer.
        intermediate.copy_(input)
        norm_module.run_prepost(
            input, bias, residual, weight_pre, weight, intermediate, output, hidden,
            has_residual,
        )
        want_out, want_y = _reference_prepost(
            input, bias, residual, weight_pre, weight, dtype, has_residual
        )
    elif mode == "prenorm":
        norm_module.run_prenorm(
            input, bias, residual, weight_pre, weight, shared, barrier_ready, barrier_wait,
            intermediate, output, hidden,
        )
        want_out, want_y = _reference_prenorm(
            input, bias, residual, weight_pre, weight, dtype
        )
    else:
        norm_module.run_oneshot(
            input, bias, residual, weight, shared, barrier_ready, barrier_wait, intermediate,
            output, hidden,
        )
        want_out, want_y = _reference_oneshot(input, bias, residual, weight, dtype)
    torch.cuda.synchronize()

    tol = _tolerance(dtype)
    torch.testing.assert_close(output.float(), want_out, **tol)
    # The kernels write the new residual to the intermediate buffer, except the pre/post
    # kernel when the residual add is compiled out, which leaves the buffer untouched.
    if mode != "prepost" or has_residual:
        torch.testing.assert_close(intermediate.float(), want_y, **tol)


@pytest.mark.parametrize(
    "mode,dtype,hidden,has_residual",
    [
        # Deadlock shapes: hidden_size / VEC_SIZE is not a multiple of the warp size.
        ("prepost", torch.bfloat16, 896, True),
        ("prepost", torch.float16, 1152, True),
        # Wrong-value shapes: several chunks per thread.
        ("prepost", torch.float32, 6144, True),
        ("prepost", torch.float32, 8192, True),
        # Controls that also cover the residual-free pre-norm recomputation.
        ("prepost", torch.bfloat16, 2048, True),
        ("prepost", torch.bfloat16, 2048, False),
        ("prenorm", torch.bfloat16, 896, True),
        ("prenorm", torch.float16, 1152, True),
        ("prenorm", torch.float32, 5120, True),
        ("prenorm", torch.bfloat16, 2048, True),
    ],
)
def test_fused_norm(norm_module, mode, dtype, hidden, has_residual):
    _run_case(norm_module, mode, dtype, hidden, 1, has_residual)


def test_fused_prenorm_multiple_rows_per_block(norm_module):
    # 25 rows over at most MAX_ALL_REDUCE_BLOCKS blocks leaves a block with two norms, which
    # exercises the prenorm kernel's per-norm loop and its intermediate-buffer reuse.
    _run_case(norm_module, "prenorm", torch.bfloat16, 2048, 25, True)


def test_fused_oneshot_staging_buffer_reuse(norm_module):
    # 25 rows over at most MAX_ALL_REDUCE_BLOCKS blocks leaves a block with two norms, and for
    # fp32 5120 cta_size * VEC_SIZE (4096) is smaller than the row, so this kernel stages each
    # row in dynamic shared memory and reuses that buffer for the next norm.
    _run_case(norm_module, "oneshot", torch.float32, 5120, 25, True)
