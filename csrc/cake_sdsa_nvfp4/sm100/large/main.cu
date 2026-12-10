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
// sm_100a "large": a CTA takes 4 consecutive rows and attends to the union of their keys. Small
// calls split the keys over up to 32 CTAs, and a combine kernel merges the partial outputs.
#include "../../common.cuh"
#include "cake_generated/attn_device.cuh"
#include "cake_generated/combine_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int kSmemBytes = 228352;
constexpr int kThreads = 576;
// The split choice assumes 148 SMs, the count the kernel was tuned with.
constexpr int kSms = 148;
// Key-split partials (normalized O, f32, and its log2-sum-exp) exist only while
// rows * splits <= kMaxPartialRows.
constexpr int64_t kMaxPartialRows = 4 * 2 * kSms;
constexpr int64_t kPartOBytes = AlignUp(sizeof(unsigned int) * kMaxPartialRows * 32 * 128);
constexpr int64_t kPartLseBytes = AlignUp(sizeof(float) * kMaxPartialRows * 32);
}  // namespace

int64_t large_workspace_bytes() { return kPartOBytes + kPartLseBytes; }

void large_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
               double bmm1_scale, double bmm2_scale, TensorView out, char* workspace) {
  const int64_t num_rows = query.size(0);
  const int rows = static_cast<int>(num_rows / block_table.size(0));
  const int64_t table_width = block_table.size(1);
  const int device = query.device().device_id;
  cudaStream_t stream = Stream(device);
  // K and V are dequantized to e * sf / 6 (the stock conversion), so both scales take the 6 back;
  // P is RN_E4M3(448 p), with the row sum over p, so the output also divides by 448.
  const float scale_log2 = static_cast<float>(bmm1_scale * 6.0 * 1.4426950408889634);
  const float out_scale = static_cast<float>(bmm2_scale * 6.0 / 448.0);
  auto* part_o = reinterpret_cast<unsigned int*>(workspace);  // bf16x2 words
  auto* part_lse = reinterpret_cast<float*>(workspace + kPartOBytes);

  // 4 query rows per CTA; split each row's 2048 keys (powers of two, 16-key tiles) until the grid
  // fills the SMs.
  const int64_t groups = (num_rows + 3) / 4;
  int splits = 1;
  while (splits < 32 && groups * splits * 2 <= kSms && num_rows * splits * 2 <= kMaxPartialRows) {
    splits *= 2;
  }
  const int tiles = 2048 / 16 / splits;

  auto attn = cake_large_attn::device::kernel_kf_large_cake_attn;
  SetMaxDynamicSmem(reinterpret_cast<const void*>(attn), kSmemBytes, device);
  dim3 grid(static_cast<unsigned>(groups), static_cast<unsigned>(splits), 1);
  attn<<<grid, kThreads, kSmemBytes, stream>>>(
      Ptr<unsigned int>(query), Ptr<unsigned int>(kv_cache), Ptr<int>(positions),
      Ptr<int>(block_table), Ptr<unsigned int>(out), part_o, part_lse, static_cast<int>(num_rows),
      rows, static_cast<int>(table_width), tiles, scale_log2, out_scale);
  CheckCuda(cudaGetLastError(), "large attention launch");
  if (splits == 1) return;
  cake_large_combine::device::
      kernel_kf_large_cake_combine<<<dim3(static_cast<unsigned>(num_rows), 4, 1), 256, 0, stream>>>(
          part_o, part_lse, Ptr<unsigned int>(out), static_cast<int>(num_rows), splits, out_scale);
  CheckCuda(cudaGetLastError(), "large combine launch");
}
