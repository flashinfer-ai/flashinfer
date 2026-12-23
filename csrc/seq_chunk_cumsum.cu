/*
 * Copyright (c) 2025 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "flashinfer/mamba/seq_chunk_cumsum.cuh"
#include "tvm_ffi_utils.h"

using namespace flashinfer::mamba;
using tvm::ffi::Optional;

void seq_chunk_cumsum(TensorView seq_idx, TensorView chunk_indices, TensorView chunk_offsets,
                      TensorView output, Optional<TensorView> tile_state, int64_t chunk_size,
                      int64_t num_logical_chunks, int64_t num_seqs) {
  CHECK_INPUT(seq_idx);
  CHECK_INPUT(chunk_indices);
  CHECK_INPUT(chunk_offsets);
  CHECK_INPUT(output);

  auto stream = get_stream(seq_idx.device());

  uint8_t* tile_state_ptr = nullptr;
  std::size_t tile_state_size = 0;
  if (tile_state.has_value()) {
    const auto& ts = tile_state.value();
    CHECK_INPUT_AND_TYPE(ts, dl_uint8);
    CHECK_DIM(1, ts);
    CHECK_DEVICE(seq_idx, ts);
    tile_state_ptr = static_cast<uint8_t*>(ts.data_ptr());
    tile_state_size = static_cast<std::size_t>(ts.shape()[0]);
    const std::size_t required_tile_state_bytes =
        SeqChunkCumsumWorkspaceSize(static_cast<int>(num_seqs));
    TVM_FFI_ICHECK_GE(tile_state_size, required_tile_state_bytes)
        << "tile_state buffer too small: got " << tile_state_size << " bytes, expected at least "
        << required_tile_state_bytes << " bytes for num_seqs=" << num_seqs;
  }

  cudaError_t status;
  DISPATCH_DLPACK_IDTYPE_TO_CTYPE(seq_idx.dtype(), SeqIdxT, [&] {
    status = SeqChunkCumsumLauncher(static_cast<const SeqIdxT*>(seq_idx.data_ptr()),
                                    static_cast<const int32_t*>(chunk_indices.data_ptr()),
                                    static_cast<const int32_t*>(chunk_offsets.data_ptr()),
                                    static_cast<int32_t*>(output.data_ptr()), tile_state_ptr,
                                    tile_state_size, static_cast<int>(chunk_size),
                                    static_cast<int>(num_logical_chunks),
                                    static_cast<int>(num_seqs), stream);
    return true;
  });

  TVM_FFI_ICHECK(status == cudaSuccess)
      << "SeqChunkCumsumLauncher failed: " << cudaGetErrorString(status);
}

int64_t seq_chunk_cumsum_tile_state_size(int64_t num_seqs) {
  return static_cast<int64_t>(SeqChunkCumsumWorkspaceSize(static_cast<int>(num_seqs)));
}
