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

from flashinfer.comm.pcie_ipc_ar import get_pcie_ipc_comm_module
from flashinfer.comm.pcie_ipc_policy import IpcVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_FLASHINFER_INCLUDE = str(_REPO_ROOT / "include")

_CPP_SOURCE = r"""
int64_t run_select_staging_slot_stress(torch::Tensor signal_words,
                                       torch::Tensor thrash_buf,
                                       std::vector<int64_t> grid_schedule);
"""

_CUDA_SOURCE = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include <flashinfer/comm/pcie_ipc_common.cuh>

namespace {

__global__ void staging_slot_probe_kernel(uint32_t* self_signal,
                                          uint32_t* thrash,
                                          uint32_t thrash_mask,
                                          uint32_t expected_slot,
                                          uint32_t* mismatches) {
  // Perturb CTA scheduling & L2 traffic before entering select_staging_slot.
  const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) & thrash_mask;
  if ((blockIdx.x & 1U) == 0U) {
    thrash[idx] ^= (blockIdx.x + 1U);
  }
  const uint32_t slot =
      flashinfer::comm::pcie_ipc::common::select_staging_slot(self_signal, 0, 1);
  if (slot != expected_slot) {
    atomicAdd(mismatches, 1U);
  }
}

}  // namespace

int64_t run_select_staging_slot_stress(torch::Tensor signal_words,
                                       torch::Tensor thrash_buf,
                                       std::vector<int64_t> grid_schedule) {
  TORCH_CHECK(signal_words.is_cuda() && signal_words.numel() >= 2, "expected >=2 signal words");
  auto mismatches = torch::zeros({1}, signal_words.options().dtype(torch::kInt32));
  uint32_t* sig_ptr = reinterpret_cast<uint32_t*>(signal_words.data_ptr());
  uint32_t* thrash_ptr = reinterpret_cast<uint32_t*>(thrash_buf.data_ptr());
  const uint32_t thrash_mask = static_cast<uint32_t>(thrash_buf.numel() - 1);
  uint32_t* mismatch_ptr = reinterpret_cast<uint32_t*>(mismatches.data_ptr());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  for (size_t step = 0; step < grid_schedule.size(); ++step) {
    const uint32_t blocks = static_cast<uint32_t>(grid_schedule[step]);
    const uint32_t expected = static_cast<uint32_t>(step & 1U);
    staging_slot_probe_kernel<<<blocks, 256, 0, stream>>>(
        sig_ptr, thrash_ptr, thrash_mask, expected, mismatch_ptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return static_cast<int64_t>(mismatches.item<int32_t>());
}
"""


@pytest.mark.parametrize(
    "world_size,variant", [(2, IpcVariant.STAGED), (8, IpcVariant.STAGED_RING)]
)
def test_pcie_ipc_all_reduce_rejects_numel_above_max_numel_within_align128_padding(
    world_size: int, variant: IpcVariant
) -> None:
    """Regression test for #11723: max_numel=8 bf16 (16 B) rounds max_payload_bytes
    up to 128 B via align128, but rank_stride_packs uses unrounded max_numel.
    Payloads with numel > max_numel (e.g. 64 bf16 = 128 B) must be rejected."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    module = get_pcie_ipc_comm_module()
    max_numel = 8
    elem_size = 2
    max_blocks = 4
    nbytes = module.workspace_size(world_size, max_numel, elem_size, max_blocks)
    slabs = [
        torch.empty(nbytes, dtype=torch.uint8, device="cuda") for _ in range(world_size)
    ]
    ptrs = [int(s.data_ptr()) for s in slabs]
    handle = module.init(ptrs, 0, max_numel, elem_size, max_blocks)
    try:
        oversized_inp = torch.ones(64, dtype=torch.bfloat16, device="cuda")
        oversized_out = torch.empty_like(oversized_inp)
        with pytest.raises(Exception, match="payload exceeds the workspace capacity"):
            module.all_reduce(
                handle,
                oversized_inp,
                oversized_out,
                1,
                32,
                int(variant),
                False,
            )
    finally:
        module.dispose(handle)


def test_select_staging_slot_multi_cta_alternating_parity_and_dynamic_grid() -> None:
    """Regression test for #11725: select_staging_slot / retire_call_epoch must
    keep all CTAs on the same alternating double-buffer slot across dynamic gridDim.x."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    major, minor = torch.cuda.get_device_capability()
    gencode = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"
    ext = load_inline(
        name="test_pcie_ipc_staging_slot",
        cpp_sources=[_CPP_SOURCE],
        cuda_sources=[_CUDA_SOURCE],
        extra_include_paths=[_FLASHINFER_INCLUDE],
        extra_cuda_cflags=["--expt-relaxed-constexpr", gencode],
        functions=["run_select_staging_slot_stress"],
        verbose=False,
    )

    signal_words = torch.zeros(2, dtype=torch.int32, device="cuda")
    thrash_buf = torch.zeros(1 << 20, dtype=torch.int32, device="cuda")
    base_grids = [1, 16, 7, 64, 32, 3, 48, 1]
    schedule = base_grids * 250  # 2,000 launches across varying gridDim.x

    mismatches = ext.run_select_staging_slot_stress(signal_words, thrash_buf, schedule)
    assert mismatches == 0
    words_host = signal_words.cpu().tolist()
    assert words_host[0] == len(schedule)
    assert words_host[1] == 0
