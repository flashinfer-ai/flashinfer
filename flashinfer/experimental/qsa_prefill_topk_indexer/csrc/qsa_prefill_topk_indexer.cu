// Copyright (c) 2026 by FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
//
// QSA stage-1 prefill top-k block indexer for SM107 over a flat BF16 key
// tensor with per-row key ranges: fused BF16 tensor-core scoring and exact
// top-512 block selection per query row, expanded to token ids with the
// causal tail (int32 [rows, 2051], -1 padded).
//
// The [rows, max_row_keys] score matrix is never materialised. Each row's key
// range is cut into splits; a strided sample of a split gives a score
// threshold, and one scoring pass appends every block at or above it to a
// candidate list. The result is exact, not approximate: a split that ends
// with fewer than min(512, blocks in split) candidates is re-run with
// threshold 0, and a list that approaches its capacity is compacted to its
// top entries with an exact radix select, so the union of a row's lists
// always contains its top 512. The final kernel selects the top 512 of the
// union. Ties on the float32 score break toward the lower block index, so
// the output is bitwise repeatable. See the PyTorch reference and the
// tie-aware check in tests/experimental/test_qsa_prefill_topk_indexer.py.
//
// This file is the TVM-FFI launcher. The kernels and their device helpers are
// framework-independent raw-pointer code in qsa_prefill_topk_indexer_kernels.cuh.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_set>

#include "tvm_ffi_utils.h"

namespace ffi = tvm::ffi;
using ffi::TensorView;

#include "qsa_prefill_topk_indexer_kernels.cuh"

// ---------------------------------------------------------------- host
namespace {

struct LaunchPlan {
  int rowTiles;
  int nsplit;
  size_t candBytes;     // rows * nsplit candidate lists of CAPC uint64 keys
  size_t scratchBytes;  // candidate lists + one int32 count per list
};

// Split count and scratch size depend on tensor shapes and max_row_keys only.
LaunchPlan MakePlan(int64_t rows64, int64_t max_row_keys) {
  const int rows = static_cast<int>(rows64);
  const int rowTiles = (rows + BMROWS - 1) / BMROWS;
  const int mrk = static_cast<int>(max_row_keys);
  int nsplit = 1;
  if (mrk > TOPK) {
    const int low_target = rowTiles < 25 ? 192 : 224;
    int want = rowTiles < 64 ? (low_target / rowTiles) : ((256 + rowTiles - 1) / rowTiles);
    int bychunk = (mrk + 768 - 1) / 768;
    if (bychunk < 1) bychunk = 1;
    nsplit = want < bychunk ? want : bychunk;
    if (nsplit < 1) nsplit = 1;
    if (nsplit > 16) nsplit = 16;
  }
  LaunchPlan p{rowTiles, nsplit, 0, 0};
  if (mrk > TOPK) {
    const size_t slots = static_cast<size_t>(rows) * nsplit;
    p.candBytes = slots * static_cast<size_t>(CAPC) * 8;
    p.scratchBytes = p.candBytes + slots * 4;
  }
  return p;
}

std::mutex g_attr_mu;
std::unordered_set<int> g_attr_devices;

// Raises on a failed CUDA runtime call or kernel launch, so the Python entry
// point neither counts the call as dispatched nor returns the output.
void CheckCuda(cudaError_t status, const char* what) {
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "qsa_prefill_topk_indexer: " << what << " failed: " << cudaGetErrorString(status);
}

}  // namespace

// Bytes of caller-provided scratch a call with these shapes needs (0 when no
// row can exceed the selection budget).
int64_t ScratchBytes(int64_t rows, int64_t max_row_keys) {
  if (rows <= 0) return 0;
  return static_cast<int64_t>(MakePlan(rows, max_row_keys).scratchBytes);
}

void Run(TensorView q, TensorView compressed_keys, TensorView row_starts, TensorView row_ends,
         TensorView query_positions, TensorView sequence_lengths_for_rows, int64_t max_row_keys,
         TensorView scratch, TensorView selected) {
  const int rows = static_cast<int>(q.shape()[0]);
  const int nkeys = static_cast<int>(compressed_keys.shape()[0]);
  if (rows <= 0) return;
  const int mrk = static_cast<int>(max_row_keys);
  const LaunchPlan plan = MakePlan(rows, max_row_keys);
  const int rowTiles = plan.rowTiles;
  const int nsplit = plan.nsplit;
  TVM_FFI_ICHECK(static_cast<size_t>(scratch.numel()) * 8 >= plan.scratchBytes)
      << "qsa_prefill_topk_indexer: scratch is smaller than ScratchBytes(rows, max_row_keys)";

  ffi::CUDADeviceGuard device_guard(selected.device().device_id);
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(kDLCUDA, selected.device().device_id));
  {
    // A device is recorded only after the opt-in succeeds, so a failed setup
    // is retried by the next call instead of being skipped.
    std::lock_guard<std::mutex> lock(g_attr_mu);
    const int device_id = selected.device().device_id;
    if (g_attr_devices.count(device_id) == 0) {
      CheckCuda(cudaFuncSetAttribute(qsa_score<128>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SHBYTES),
                "cudaFuncSetAttribute(qsa_score<128>)");
      CheckCuda(cudaFuncSetAttribute(qsa_score<256>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     SHBYTES),
                "cudaFuncSetAttribute(qsa_score<256>)");
      g_attr_devices.insert(device_id);
    }
  }

  uint64_t* cand = static_cast<uint64_t*>(scratch.data_ptr());
  int* cnts = reinterpret_cast<int*>(static_cast<char*>(scratch.data_ptr()) + plan.candBytes);

  if (mrk > TOPK) {
    const bool conservative_z = (rows >= 16000 && mrk <= 12288) || (rows < 2000 && mrk > 40000);
    const float sample_z = conservative_z ? 4.8f : ((rows < 2400 && mrk > 40000) ? 4.0f : 3.5f);
    qsa_score<128><<<rowTiles * nsplit, 128, SHBYTES, stream>>>(
        (const __nv_bfloat16*)q.data_ptr(), (const __nv_bfloat16*)compressed_keys.data_ptr(),
        (const int*)row_starts.data_ptr(), (const int*)row_ends.data_ptr(), cand, cnts, rows, nkeys,
        rowTiles, nsplit, sample_z);
    // A rejected launch leaves the candidate counts unwritten: stop before the
    // final kernel reads them.
    CheckCuda(cudaGetLastError(), "qsa_score launch");
  }
  if ((rows < 800 || (rows < 900 && nsplit >= 8)) && mrk > TOPK)
    qsa_final_cta<256><<<rows, 256, 0, stream>>>((const int*)row_starts.data_ptr(),
                                                 (const int*)row_ends.data_ptr(),
                                                 (const int64_t*)query_positions.data_ptr(), cand,
                                                 cnts, (int32_t*)selected.data_ptr(), rows, nsplit);
  else if (rows < 4096 && mrk > TOPK)
    qsa_final_cta<128><<<rows, 128, 0, stream>>>((const int*)row_starts.data_ptr(),
                                                 (const int*)row_ends.data_ptr(),
                                                 (const int64_t*)query_positions.data_ptr(), cand,
                                                 cnts, (int32_t*)selected.data_ptr(), rows, nsplit);
  else
    qsa_final<<<(rows + 3) / 4, 128, 0, stream>>>(
        (const int*)row_starts.data_ptr(), (const int*)row_ends.data_ptr(),
        (const int64_t*)query_positions.data_ptr(), cand, cnts, (int32_t*)selected.data_ptr(), rows,
        nsplit);
  CheckCuda(cudaGetLastError(), "final selection launch");
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, Run);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(scratch_bytes, ScratchBytes);
