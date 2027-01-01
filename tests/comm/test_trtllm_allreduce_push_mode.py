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
torch::Tensor run_oneshot_push_single_rank(
    torch::Tensor input, torch::Tensor comm_buffers, int64_t local_rank);
torch::Tensor run_multirank_allreduce(
    torch::Tensor inputs, bool two_shot, bool push_mode);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <flashinfer/comm/trtllm_allreduce.cuh>

using namespace flashinfer::trtllm_allreduce;

namespace {

template <typename T, int RANKS_PER_NODE>
void launch_oneshot_single_rank_impl(
    torch::Tensor const& input, torch::Tensor& comm_buffers, torch::Tensor& output,
    int64_t local_rank, cudaStream_t stream) {
  int64_t const n = input.numel();
  auto barriers_in = torch::full(
      {RANKS_PER_NODE, 64}, 1,
      torch::TensorOptions().dtype(torch::kInt32).device(input.device()));
  auto barriers_out = torch::zeros(
      {RANKS_PER_NODE, 64},
      torch::TensorOptions().dtype(torch::kInt32).device(input.device()));

  AllReduceParams<T> params{};
  params.elts_total = static_cast<size_t>(n);
  params.elts_per_block = static_cast<size_t>(n);
  params.ranks_per_node = RANKS_PER_NODE;
  params.local_rank = static_cast<size_t>(local_rank);
  params.barrier_flag = 1;
  params.local_input_buffer_ptr = input.data_ptr();
  params.local_output_buffer_ptr = output.data_ptr();
  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    params.peer_comm_buffer_ptrs[r] = comm_buffers[r].data_ptr();
    params.peer_barrier_ptrs_in[r] =
        reinterpret_cast<uint32_t*>(barriers_in[r].data_ptr());
    params.peer_barrier_ptrs_out[r] =
        reinterpret_cast<uint32_t*>(barriers_out[r].data_ptr());
  }

  oneShotAllReduceKernel<T, RANKS_PER_NODE, /*COPY_INPUT=*/true, /*PUSH_MODE=*/true>
      <<<1, 32, 0, stream>>>(params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, int RANKS_PER_NODE, bool PUSH_MODE>
void launch_multirank_impl(
    torch::Tensor const& inputs, torch::Tensor& outputs, bool two_shot,
    cudaStream_t cur_stream) {
  int64_t const n = inputs.size(1);
  int64_t const comm_cols = (!two_shot && PUSH_MODE) ? RANKS_PER_NODE * n : n;
  auto comm_buffers = torch::zeros(
      {RANKS_PER_NODE, comm_cols},
      torch::TensorOptions().dtype(inputs.dtype()).device(inputs.device()));
  auto barriers_in = torch::zeros(
      {RANKS_PER_NODE, 256},
      torch::TensorOptions().dtype(torch::kInt32).device(inputs.device()));
  auto barriers_out = torch::zeros(
      {RANKS_PER_NODE, 256},
      torch::TensorOptions().dtype(torch::kInt32).device(inputs.device()));

  cudaEvent_t ready_ev = nullptr;
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready_ev, cudaEventDisableTiming));
  C10_CUDA_CHECK(cudaEventRecord(ready_ev, cur_stream));

  cudaStream_t streams[RANKS_PER_NODE];
  cudaEvent_t done_evs[RANKS_PER_NODE];
  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&done_evs[r], cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaStreamWaitEvent(streams[r], ready_ev, 0));
  }

  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    AllReduceParams<T> params{};
    params.elts_total = static_cast<size_t>(n);
    params.ranks_per_node = RANKS_PER_NODE;
    params.local_rank = static_cast<size_t>(r);
    params.barrier_flag = 1;
    params.local_input_buffer_ptr = inputs[r].data_ptr();
    params.local_output_buffer_ptr = outputs[r].data_ptr();
    for (int k = 0; k < RANKS_PER_NODE; ++k) {
      params.peer_comm_buffer_ptrs[k] = comm_buffers[k].data_ptr();
      params.peer_barrier_ptrs_in[k] =
          reinterpret_cast<uint32_t*>(barriers_in[k].data_ptr());
      params.peer_barrier_ptrs_out[k] =
          reinterpret_cast<uint32_t*>(barriers_out[k].data_ptr());
    }

    if (two_shot) {
      params.elts_per_rank = static_cast<size_t>(n / RANKS_PER_NODE);
      params.rank_offset = static_cast<size_t>(r) * params.elts_per_rank;
      params.elts_per_block = params.elts_per_rank;
      twoShotAllReduceKernel<T, RANKS_PER_NODE, /*COPY_INPUT=*/true, PUSH_MODE>
          <<<1, 32, 0, streams[r]>>>(params);
    } else {
      params.elts_per_block = static_cast<size_t>(n);
      oneShotAllReduceKernel<T, RANKS_PER_NODE, /*COPY_INPUT=*/true, PUSH_MODE>
          <<<1, 32, 0, streams[r]>>>(params);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(done_evs[r], streams[r]));
  }

  for (int r = 0; r < RANKS_PER_NODE; ++r) {
    C10_CUDA_CHECK(cudaStreamWaitEvent(cur_stream, done_evs[r], 0));
    C10_CUDA_CHECK(cudaStreamSynchronize(streams[r]));
    C10_CUDA_CHECK(cudaEventDestroy(done_evs[r]));
    C10_CUDA_CHECK(cudaStreamDestroy(streams[r]));
  }
  C10_CUDA_CHECK(cudaEventDestroy(ready_ev));
}

template <typename T>
void dispatch_oneshot_single_rank(
    torch::Tensor const& input, torch::Tensor& comm_buffers, torch::Tensor& output,
    int64_t world_size, int64_t local_rank, cudaStream_t stream) {
  switch (world_size) {
    case 2:
      launch_oneshot_single_rank_impl<T, 2>(input, comm_buffers, output, local_rank, stream);
      break;
    case 4:
      launch_oneshot_single_rank_impl<T, 4>(input, comm_buffers, output, local_rank, stream);
      break;
    default:
      TORCH_CHECK(false, "Unsupported world_size: ", world_size);
  }
}

template <typename T>
void dispatch_multirank(
    torch::Tensor const& inputs, torch::Tensor& outputs, bool two_shot, bool push_mode,
    cudaStream_t cur_stream) {
  int64_t const world_size = inputs.size(0);
  if (push_mode) {
    switch (world_size) {
      case 2:
        launch_multirank_impl<T, 2, true>(inputs, outputs, two_shot, cur_stream);
        break;
      case 4:
        launch_multirank_impl<T, 4, true>(inputs, outputs, two_shot, cur_stream);
        break;
      case 8:
        launch_multirank_impl<T, 8, true>(inputs, outputs, two_shot, cur_stream);
        break;
      default:
        TORCH_CHECK(false, "Unsupported world_size: ", world_size);
    }
  } else {
    switch (world_size) {
      case 2:
        launch_multirank_impl<T, 2, false>(inputs, outputs, two_shot, cur_stream);
        break;
      case 4:
        launch_multirank_impl<T, 4, false>(inputs, outputs, two_shot, cur_stream);
        break;
      case 8:
        launch_multirank_impl<T, 8, false>(inputs, outputs, two_shot, cur_stream);
        break;
      default:
        TORCH_CHECK(false, "Unsupported world_size: ", world_size);
    }
  }
}

}  // namespace

torch::Tensor run_oneshot_push_single_rank(
    torch::Tensor input, torch::Tensor comm_buffers, int64_t local_rank) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 1);
  TORCH_CHECK(comm_buffers.is_cuda() && comm_buffers.is_contiguous() && comm_buffers.dim() == 2);
  int64_t const world_size = comm_buffers.size(0);
  int64_t const n = input.numel();
  TORCH_CHECK(comm_buffers.size(1) == world_size * n);
  TORCH_CHECK(local_rank >= 0 && local_rank < world_size);

  c10::cuda::CUDAGuard guard(input.device());
  auto output = torch::empty_like(input);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (input.scalar_type() == torch::kFloat16) {
    dispatch_oneshot_single_rank<half>(input, comm_buffers, output, world_size, local_rank, stream);
  } else if (input.scalar_type() == torch::kBFloat16) {
    dispatch_oneshot_single_rank<__nv_bfloat16>(
        input, comm_buffers, output, world_size, local_rank, stream);
  } else if (input.scalar_type() == torch::kFloat32) {
    dispatch_oneshot_single_rank<float>(
        input, comm_buffers, output, world_size, local_rank, stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype");
  }
  return output;
}

torch::Tensor run_multirank_allreduce(
    torch::Tensor inputs, bool two_shot, bool push_mode) {
  TORCH_CHECK(inputs.is_cuda() && inputs.is_contiguous() && inputs.dim() == 2);
  int64_t const world_size = inputs.size(0);
  int64_t const n = inputs.size(1);
  if (two_shot) {
    TORCH_CHECK(n % world_size == 0);
  }

  c10::cuda::CUDAGuard guard(inputs.device());
  auto outputs = torch::empty_like(inputs);
  cudaStream_t cur_stream = at::cuda::getCurrentCUDAStream();

  if (inputs.scalar_type() == torch::kFloat16) {
    dispatch_multirank<half>(inputs, outputs, two_shot, push_mode, cur_stream);
  } else if (inputs.scalar_type() == torch::kBFloat16) {
    dispatch_multirank<__nv_bfloat16>(inputs, outputs, two_shot, push_mode, cur_stream);
  } else if (inputs.scalar_type() == torch::kFloat32) {
    dispatch_multirank<float>(inputs, outputs, two_shot, push_mode, cur_stream);
  } else {
    TORCH_CHECK(false, "Unsupported dtype");
  }
  return outputs;
}
"""


@pytest.fixture(scope="module")
def allreduce_push_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    return load_inline(
        name="test_trtllm_allreduce_push_mode",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE, _SPDLOG_INCLUDE],
        extra_cuda_cflags=[*_CUDA_FLAGS, gencode],
        functions=["run_oneshot_push_single_rank", "run_multirank_allreduce"],
        verbose=False,
    )


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_oneshot_push_mode_reads_local_shared_buffer(
    allreduce_push_module, world_size, dtype
):
    """PUSH_MODE must read from local_shared_buffer rather than buffers[local_rank]."""
    n = 512
    slot_vals = [10.0 * (i + 1) for i in range(world_size)]
    expected_sum = sum(slot_vals)

    for local_rank in range(world_size):
        # Poison every peer comm buffer except local_rank's own shared buffer.
        comm_buffers = torch.full(
            (world_size, world_size * n), 1000.0, device="cuda", dtype=dtype
        )
        for src_rank, val in enumerate(slot_vals):
            comm_buffers[local_rank, src_rank * n : (src_rank + 1) * n] = val
        local_input = torch.full(
            (n,), slot_vals[local_rank], device="cuda", dtype=dtype
        )

        output = allreduce_push_module.run_oneshot_push_single_rank(
            local_input, comm_buffers, local_rank
        )
        expected = torch.full((n,), expected_sum, device="cuda", dtype=dtype)
        assert torch.equal(output, expected), (
            f"world_size={world_size}, local_rank={local_rank}, dtype={dtype}: "
            f"got {output[0].item()}, expected {expected_sum}"
        )


@pytest.mark.parametrize("two_shot", [False, True], ids=["oneshot", "twoshot"])
@pytest.mark.parametrize(
    "dtype,per_rank_vals,expected_val",
    [
        # Canonical order (((a + b) + c) + d) rounds b and c away against a, yielding 0.0;
        # any rotated order cancels a + d first and yields b + c != 0.0.
        (torch.float16, [1024.0, 0.5, 0.5, -1024.0], 0.0),
        (torch.bfloat16, [128.0, 0.25, 0.25, -128.0], 0.0),
        (torch.float32, [16777216.0, 0.5, 0.5, -16777216.0], 0.0),
    ],
)
def test_push_mode_cross_rank_determinism_and_pull_parity(
    allreduce_push_module, two_shot, dtype, per_rank_vals, expected_val
):
    """PUSH_MODE must reduce in canonical rank order (0..R-1) across all ranks and chunks."""
    world_size = len(per_rank_vals)
    if torch.cuda.get_device_properties(0).multi_processor_count < world_size:
        pytest.skip(
            f"Requires >= {world_size} SMs for concurrent single-GPU simulation"
        )

    n = 1024
    inputs = torch.empty((world_size, n), device="cuda", dtype=dtype)
    for r, val in enumerate(per_rank_vals):
        inputs[r].fill_(val)

    out_push = allreduce_push_module.run_multirank_allreduce(inputs, two_shot, True)
    out_pull = allreduce_push_module.run_multirank_allreduce(inputs, two_shot, False)

    expected = torch.full((world_size, n), expected_val, device="cuda", dtype=dtype)
    assert torch.equal(out_pull, expected)
    assert torch.equal(out_push, out_pull), (
        f"two_shot={two_shot}, dtype={dtype}: "
        f"push per-rank/chunk samples={[out_push[r, ::256].tolist() for r in range(world_size)]}"
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("two_shot", [False, True], ids=["oneshot", "twoshot"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_push_mode_matches_pull_mode_random(
    allreduce_push_module, world_size, two_shot, dtype
):
    """Random non-uniform inputs produce bit-identical results between PUSH_MODE and pull mode."""
    if torch.cuda.get_device_properties(0).multi_processor_count < world_size:
        pytest.skip(
            f"Requires >= {world_size} SMs for concurrent single-GPU simulation"
        )

    torch.manual_seed(42 + world_size)
    n = 256 * world_size
    inputs = torch.randn((world_size, n), device="cuda", dtype=dtype)

    out_push = allreduce_push_module.run_multirank_allreduce(inputs, two_shot, True)
    out_pull = allreduce_push_module.run_multirank_allreduce(inputs, two_shot, False)

    assert torch.equal(out_push, out_pull)
    for r in range(1, world_size):
        assert torch.equal(out_push[r], out_push[0])
