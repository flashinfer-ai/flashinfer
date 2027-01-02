import os
import pathlib

import pytest
import torch
from torch.utils.cpp_extension import load_inline

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FLASHINFER_INCLUDE = str(_REPO_ROOT / "include")
_SPDLOG_INCLUDE = str(_REPO_ROOT / "3rdparty" / "spdlog" / "include")
_CUDA_FLAGS = [
    "-std=c++17",
    "--expt-relaxed-constexpr",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
]

_CPP_SOURCE = r"""
torch::Tensor run_twoshot_multirank(
    torch::Tensor inputs, bool push_mode, int64_t iters);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <flashinfer/comm/trtllm_allreduce.cuh>

using namespace flashinfer::trtllm_allreduce;

namespace {

template <typename T, int RANKS_PER_NODE, bool PUSH_MODE>
torch::Tensor launch_twoshot_impl(torch::Tensor inputs, int64_t iters) {
  auto const num_elts = static_cast<size_t>(inputs.size(1));
  constexpr size_t kVecSize = 16 / sizeof(T);

  AllReduceParams<T> probe{};
  probe.elts_total = num_elts;
  probe.ranks_per_node = RANKS_PER_NODE;
  probe.local_rank = 0;
  auto [blocks, threads] =
      kernelLaunchConfig<T>(AllReduceStrategyType::TWOSHOT, probe, kVecSize);

  int device = inputs.get_device();
  int sm_count = 0;
  int max_blocks_per_sm = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks_per_sm,
      twoShotAllReduceKernel<T, RANKS_PER_NODE, true, PUSH_MODE>,
      threads,
      0));
  if (RANKS_PER_NODE * blocks > sm_count * max_blocks_per_sm) {
    return torch::empty({0}, inputs.options());
  }

  // Retain every iteration's output so callers can validate each iteration
  // independently rather than only observing the final iteration.
  auto outputs = torch::empty({iters, RANKS_PER_NODE, inputs.size(1)}, inputs.options());

  T* d_comm[RANKS_PER_NODE] = {};
  uint32_t* d_bi[RANKS_PER_NODE] = {};
  uint32_t* d_bo[RANKS_PER_NODE] = {};
  cudaStream_t streams[RANKS_PER_NODE] = {};
  constexpr size_t kBarrierBytes = 4096 * sizeof(uint32_t);

  // Ensure PyTorch's stream has finished populating `inputs` before non-blocking
  // worker streams read from it.
  C10_CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));

  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    C10_CUDA_CHECK(cudaMalloc(&d_comm[r], num_elts * sizeof(T)));
    C10_CUDA_CHECK(cudaMalloc(&d_bi[r], kBarrierBytes));
    C10_CUDA_CHECK(cudaMalloc(&d_bo[r], kBarrierBytes));
    C10_CUDA_CHECK(cudaMemsetAsync(d_bi[r], 0, kBarrierBytes, streams[r]));
    C10_CUDA_CHECK(cudaMemsetAsync(d_bo[r], 0, kBarrierBytes, streams[r]));
  }
  // All barrier arrays must be zeroed before any rank enters block_barrier.
  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    C10_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
  }

  auto const* in_base = reinterpret_cast<T const*>(inputs.data_ptr());
  auto* out_base = reinterpret_cast<T*>(outputs.data_ptr());

  for (int64_t it = 0; it < iters; ++it) {
    size_t const iter_base = static_cast<size_t>(it) * RANKS_PER_NODE * num_elts;
    for (int r = 0; r < RANKS_PER_NODE; ++r) {
      AllReduceParams<T> p{};
      p.elts_total = num_elts;
      p.ranks_per_node = RANKS_PER_NODE;
      p.local_rank = r;
      p.barrier_flag = static_cast<uint32_t>(it + 1);
      p.local_input_buffer_ptr = in_base + static_cast<size_t>(r) * num_elts;
      p.local_output_buffer_ptr = out_base + iter_base + static_cast<size_t>(r) * num_elts;
      for (int k = 0; k < RANKS_PER_NODE; ++k) {
        p.peer_comm_buffer_ptrs[k] = d_comm[k];
        p.peer_barrier_ptrs_in[k] = d_bi[k];
        p.peer_barrier_ptrs_out[k] = d_bo[k];
      }
      auto [b, t] =
          kernelLaunchConfig<T>(AllReduceStrategyType::TWOSHOT, p, kVecSize);
      twoShotAllReduceKernel<T, RANKS_PER_NODE, true, PUSH_MODE>
          <<<b, t, 0, streams[r]>>>(p);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    for (int r = 0; r < RANKS_PER_NODE; ++r) {
      C10_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
    }
  }

  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    C10_CUDA_CHECK(cudaFree(d_comm[r]));
    C10_CUDA_CHECK(cudaFree(d_bi[r]));
    C10_CUDA_CHECK(cudaFree(d_bo[r]));
    C10_CUDA_CHECK(cudaStreamDestroy(streams[r]));
  }
  return outputs;
}

template <typename T, int RANKS_PER_NODE>
torch::Tensor dispatch_push_mode(
    torch::Tensor inputs, bool push_mode, int64_t iters) {
  if (push_mode) {
    return launch_twoshot_impl<T, RANKS_PER_NODE, true>(inputs, iters);
  }
  return launch_twoshot_impl<T, RANKS_PER_NODE, false>(inputs, iters);
}

template <typename T>
torch::Tensor dispatch_ranks(
    torch::Tensor inputs, bool push_mode, int64_t iters) {
  int64_t const ranks = inputs.size(0);
  if (ranks == 2) {
    return dispatch_push_mode<T, 2>(inputs, push_mode, iters);
  }
  if (ranks == 4) {
    return dispatch_push_mode<T, 4>(inputs, push_mode, iters);
  }
  TORCH_CHECK(false, "unsupported rank count: ", ranks);
}

}  // namespace

torch::Tensor run_twoshot_multirank(
    torch::Tensor inputs, bool push_mode, int64_t iters) {
  TORCH_CHECK(inputs.is_cuda() && inputs.is_contiguous(),
              "inputs must be a contiguous CUDA tensor");
  TORCH_CHECK(inputs.dim() == 2, "inputs must have shape [ranks, num_elts]");
  TORCH_CHECK(iters > 0, "iters must be positive");
  c10::cuda::CUDAGuard device_guard(inputs.device());
  switch (inputs.scalar_type()) {
    case torch::kFloat16:
      return dispatch_ranks<half>(inputs, push_mode, iters);
    case torch::kBFloat16:
      return dispatch_ranks<__nv_bfloat16>(inputs, push_mode, iters);
    case torch::kFloat32:
      return dispatch_ranks<float>(inputs, push_mode, iters);
    default:
      TORCH_CHECK(false, "unsupported dtype: ", inputs.scalar_type());
  }
}
"""


@pytest.fixture(scope="module")
def twoshot_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "0") not in ("", "0"):
        pytest.skip(
            "CUDA_LAUNCH_BLOCKING serializes launches; multi-rank block_barrier cannot run on one GPU"
        )
    major, minor = torch.cuda.get_device_capability()
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    return load_inline(
        name="test_trtllm_allreduce_twoshot_bounds",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE, _SPDLOG_INCLUDE],
        extra_cuda_cflags=[*_CUDA_FLAGS, gencode],
        functions=["run_twoshot_multirank"],
        verbose=False,
    )


def _make_exact_inputs(ranks: int, num_elts: int, dtype: torch.dtype) -> torch.Tensor:
    pattern = (torch.arange(num_elts, device="cuda", dtype=torch.float32) % 7) * 0.125
    per_rank = [(pattern + float(r + 1)).to(dtype) for r in range(ranks)]
    return torch.stack(per_rank, dim=0).contiguous()


def _run_and_validate_all_iters(
    twoshot_module,
    ranks: int,
    num_elts: int,
    dtype: torch.dtype,
    push_mode: bool,
    iters: int,
) -> None:
    inputs = _make_exact_inputs(ranks, num_elts, dtype)
    expected = inputs.float().sum(dim=0).to(dtype)

    outputs = twoshot_module.run_twoshot_multirank(inputs, push_mode, iters)
    if outputs.numel() == 0:
        pytest.skip(
            "GPU lacks concurrent CTA slots for single-GPU multi-rank simulation"
        )

    assert outputs.shape == (iters, ranks, num_elts)
    torch.testing.assert_close(
        outputs, expected.view(1, 1, num_elts).expand_as(outputs), rtol=0, atol=0
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("push_mode", [False, True])
def test_twoshot_allreduce_disjoint_blocks_small_grid(twoshot_module, dtype, push_mode):
    """Regression for #11702 with a tiny 2-rank, 2-block grid (4 CTAs total).

    When elts_per_block is not a multiple of threads_per_block * VEC_SIZE, the
    former `chunk_end = min(chunk_start + elts_per_block, elts_per_rank)` let
    trailing threads of block 0 spill into block 1's slice and double-reduce.
    """
    ranks = 2
    vec_size = 16 // torch.empty((), dtype=dtype).element_size()
    # 513 vectors per rank -> total_threads = 544 -> blocks = 2, threads = 272,
    # elts_per_block = 257 * vec_size (not divisible by 272 * vec_size).
    num_elts = ranks * 513 * vec_size
    _run_and_validate_all_iters(
        twoshot_module, ranks, num_elts, dtype, push_mode, iters=10
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("push_mode", [False, True])
def test_twoshot_allreduce_qwen_hidden_3584_tp4(twoshot_module, dtype, push_mode):
    """Regression for #11702: 129 x 3584 on TP=4 (blocks=16, threads=452, elts_per_block=7224)."""
    _run_and_validate_all_iters(
        twoshot_module,
        ranks=4,
        num_elts=129 * 3584,
        dtype=dtype,
        push_mode=push_mode,
        iters=20,
    )


@pytest.mark.parametrize("push_mode", [False, True])
def test_twoshot_allreduce_block_aligned(twoshot_module, push_mode):
    """Control case where elts_per_block is evenly covered by threads_per_block * VEC_SIZE."""
    _run_and_validate_all_iters(
        twoshot_module,
        ranks=4,
        num_elts=16 * 4096,
        dtype=torch.float16,
        push_mode=push_mode,
        iters=5,
    )
