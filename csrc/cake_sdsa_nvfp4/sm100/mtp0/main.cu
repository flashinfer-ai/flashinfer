/*
 * Copyright (c) 2026 by FlashInfer team.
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
// sm_100a "mtp0": each query row on its own; its 2048 keys are split over a cluster of 1 to 16
// CTAs, more for smaller calls, and the cluster merges the splits over distributed shared memory.
#include "../../common.cuh"
#include "cake_generated/sdsa16_launch.cuh"
#include "cake_generated/sdsa1_launch.cuh"
#include "cake_generated/sdsa2_launch.cuh"
#include "cake_generated/sdsa4_launch.cuh"
#include "cake_generated/sdsa8_launch.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
// The kernels read the FP8 query as raw bytes: a uint8 view of the same storage.
TensorView AsBytes(const TensorView& t, DLTensor& holder) {
  holder.data = t.data_ptr();
  holder.device = t.device();
  holder.ndim = t.ndim();
  holder.dtype = DLDataType{kDLUInt, 8, 1};
  holder.shape = const_cast<int64_t*>(t.shape().data());
  holder.strides = nullptr;
  holder.byte_offset = t.byte_offset();
  return TensorView(&holder);
}
}  // namespace

int64_t mtp0_workspace_bytes() { return 0; }

void mtp0_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
              double bmm1_scale, double bmm2_scale, TensorView out, char* /*workspace*/) {
  const int64_t num_rows = query.size(0);
  const int64_t table_width = block_table.size(1);
  const int64_t rows = num_rows / block_table.size(0);
  DLTensor holder;
  TensorView q8 = AsBytes(query, holder);
  // Stock arithmetic: K and V dequantize to E4M3 as e * sf / 6 and P is RN_E4M3(448 p), so the
  // scores take bmm1_scale * 6 and the output bmm2_scale * 6 / 448.
  const double scale_log2 = bmm1_scale * 6.0 * 1.4426950408889634;
  const double out_scale = bmm2_scale * 6.0 / 448.0;
  // Small calls spread each row's keys over more SMs.
  const int c = num_rows <= 1    ? 16
                : num_rows <= 16 ? 8
                : num_rows <= 32 ? 4
                : num_rows <= 64 ? 2
                                 : 1;
  switch (c) {
    case 1:
      cake_mtp0_sdsa1::Launch(q8, kv_cache, positions, block_table, out, table_width, rows,
                              scale_log2, out_scale, num_rows * 1, 1, 1);
      break;
    case 2:
      cake_mtp0_sdsa2::Launch(q8, kv_cache, positions, block_table, out, table_width, rows,
                              scale_log2, out_scale, num_rows * 2, 1, 1);
      break;
    case 4:
      cake_mtp0_sdsa4::Launch(q8, kv_cache, positions, block_table, out, table_width, rows,
                              scale_log2, out_scale, num_rows * 4, 1, 1);
      break;
    case 8:
      cake_mtp0_sdsa8::Launch(q8, kv_cache, positions, block_table, out, table_width, rows,
                              scale_log2, out_scale, num_rows * 8, 1, 1);
      break;
    default:
      cake_mtp0_sdsa16::Launch(q8, kv_cache, positions, block_table, out, table_width, rows,
                               scale_log2, out_scale, num_rows * 16, 1, 1);
      break;
  }
}
