"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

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
int64_t run_sync_and_lamport_comm_stress(torch::Tensor meta,
                                         torch::Tensor thrash_buf,
                                         std::vector<int64_t> grid_schedule,
                                         int64_t mode);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include <flashinfer/comm/trtllm_allreduce_fusion.cuh>
#include <flashinfer/comm/trtllm_moe_allreduce_fusion.cuh>

namespace {

constexpr int kNRanks = 2;
constexpr int kCommSize = 4096;

__global__ void sync_comm_probe_kernel(void** workspace,
                                       uint32_t* thrash,
                                       uint32_t thrash_mask,
                                       int expected_flag,
                                       int next_flag,
                                       uint32_t* mismatches) {
  if (threadIdx.x >= 32) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) & thrash_mask;
    thrash[idx] ^= (blockIdx.x + threadIdx.x);
  }
  flashinfer::trtllm_allreduce_fusion::SyncComm<kNRanks> comm(workspace);
  if (comm.flag_value != expected_flag) {
    atomicAdd(mismatches, 1U);
  }
  comm.update(next_flag);
}

template <typename CommT>
__global__ void lamport_comm_probe_kernel(void** workspace,
                                          uint32_t* thrash,
                                          uint32_t thrash_mask,
                                          int expected_flag,
                                          int expected_clear,
                                          int next_clear,
                                          uint32_t* mismatches) {
  if (threadIdx.x >= 32) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) & thrash_mask;
    thrash[idx] ^= (blockIdx.x + threadIdx.x);
  }
  CommT comm(workspace, 0);
  if (comm.flag_value != expected_flag || comm.clear_size != expected_clear) {
    atomicAdd(mismatches, 1U);
  }
  comm.update(next_clear);
}

}  // namespace

int64_t run_sync_and_lamport_comm_stress(torch::Tensor meta,
                                         torch::Tensor thrash_buf,
                                         std::vector<int64_t> grid_schedule,
                                         int64_t mode) {
  TORCH_CHECK(meta.is_cuda() && meta.numel() >= 8, "expected >=8 int32 metadata words");
  auto mismatches = torch::zeros({1}, meta.options().dtype(torch::kInt32));
  auto dummy_slab = torch::zeros({kCommSize * 3}, meta.options().dtype(torch::kUInt8));

  void* host_ws[kNRanks * 3 + 1] = {};
  for (int i = 0; i < kNRanks * 3; ++i) {
    host_ws[i] = dummy_slab.data_ptr();
  }
  host_ws[kNRanks * 3] = meta.data_ptr();

  void** dev_ws = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&dev_ws, sizeof(host_ws)));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(
      cudaMemcpyAsync(dev_ws, host_ws, sizeof(host_ws), cudaMemcpyHostToDevice, stream));

  uint32_t* thrash_ptr = reinterpret_cast<uint32_t*>(thrash_buf.data_ptr());
  const uint32_t thrash_mask = static_cast<uint32_t>(thrash_buf.numel() - 1);
  uint32_t* mismatch_ptr = reinterpret_cast<uint32_t*>(mismatches.data_ptr());

  int expected_flag = 0;
  int expected_clear = 0;
  for (size_t step = 0; step < grid_schedule.size(); ++step) {
    const uint32_t blocks = static_cast<uint32_t>(grid_schedule[step]);
    if (mode == 0) {
      const int next_flag = expected_flag + 1;
      sync_comm_probe_kernel<<<blocks, 256, 0, stream>>>(
          dev_ws, thrash_ptr, thrash_mask, expected_flag, next_flag, mismatch_ptr);
      expected_flag = next_flag;
    } else if (mode == 1) {
      const int next_clear = static_cast<int>((step + 1) * 16);
      lamport_comm_probe_kernel<flashinfer::trtllm_allreduce_fusion::LamportComm<kNRanks>>
          <<<blocks, 256, 0, stream>>>(dev_ws, thrash_ptr, thrash_mask, expected_flag,
                                       expected_clear, next_clear, mismatch_ptr);
      expected_flag = (expected_flag + 1) % 3;
      expected_clear = next_clear;
    } else {
      const int next_clear = static_cast<int>((step + 1) * 32);
      lamport_comm_probe_kernel<flashinfer::trtllm_moe_allreduce_fusion::LamportComm<kNRanks>>
          <<<blocks, 256, 0, stream>>>(dev_ws, thrash_ptr, thrash_mask, expected_flag,
                                       expected_clear, next_clear, mismatch_ptr);
      expected_flag = (expected_flag + 1) % 3;
      expected_clear = next_clear;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  C10_CUDA_CHECK(cudaFree(dev_ws));
  return static_cast<int64_t>(mismatches.item<int32_t>());
}
"""


@pytest.fixture(scope="module")
def comm_sync_module():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    return load_inline(
        name="test_trtllm_allreduce_fusion_comm_sync",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE, _SPDLOG_INCLUDE],
        extra_cuda_cflags=[*_CUDA_FLAGS, gencode],
        functions=["run_sync_and_lamport_comm_stress"],
        verbose=False,
    )


@pytest.mark.parametrize(
    "mode", [0, 1, 2], ids=["sync_comm", "lamport_comm", "moe_lamport_comm"]
)
def test_sync_and_lamport_comm_cross_warp_and_cross_cta_metadata_consistency(
    comm_sync_module, mode: int
) -> None:
    """Regression test for #11704: all warps and CTAs must observe consistent
    flag_value and clear_size across multi-CTA launches before block 0 updates them."""
    meta = torch.zeros(8, dtype=torch.int32, device="cuda")
    meta[3] = 4096  # comm_size
    thrash_buf = torch.zeros(1 << 20, dtype=torch.int32, device="cuda")
    schedule = [1, 8, 16, 32, 64, 7, 24, 1] * 250  # 2,000 launches

    mismatches = comm_sync_module.run_sync_and_lamport_comm_stress(
        meta, thrash_buf, schedule, mode
    )
    assert mismatches == 0
    meta_host = meta.cpu().tolist()
    assert meta_host[0] == 0  # counter reset cleanly after every launch
    if mode == 0:
        assert meta_host[1] == len(schedule)
    else:
        assert meta_host[2] == len(schedule) % 3
        assert meta_host[4] == len(schedule) * (16 if mode == 1 else 32)
