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
// sm_100a "small": each query row on its own CTA with FP8 tensor-core tiles. Small calls split each
// row's keys over up to 16 CTAs, and a combine kernel merges the splits' partial outputs.
#include <cuda_bf16.h>

#include "../../common.cuh"
#include "cake_generated/sdsa_combine_device.cuh"
#include "cake_generated/sdsa_tc_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
// The split choice assumes 148 SMs, the count the kernel was tuned with.
constexpr int kSms = 148;
constexpr int64_t kSplitFloats = 8256;     // partial output per row and split
constexpr int kSmemBytes = 219392 + 2048;  // the kernel's 219392 plus the softmax's max state

// The largest power-of-two split, at most 16, that keeps R * splits within one wave of 148 CTAs.
int SplitsFor(int64_t R) {
  int s = 1;
  while (s < 16 && R * s * 2 <= kSms) s *= 2;
  return s;
}
}  // namespace

int64_t small_workspace_bytes() { return AlignUp(sizeof(float) * kSms * kSplitFloats); }

void small_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
               double bmm1_scale, double bmm2_scale, TensorView out, char* workspace) {
  const int64_t R = query.size(0);
  const int rows = static_cast<int>(R / block_table.size(0));
  const int table_width = static_cast<int>(block_table.size(1));
  const int device = query.device().device_id;
  cudaStream_t stream = Stream(device);
  const int splits = SplitsFor(R);  // R * splits <= kSms / 2 whenever splits > 1
  const int keys = 2048 / splits;
  const int tiles = (keys + 127) / 128;
  // Stock arithmetic: K and V dequantize to E4M3(e * sf / 6), so both scales take the 6 back; P
  // goes to the PV MMA as E4M3(448 p) with p <= 1 against the exact running max, and the row sum is
  // over p.
  const float scale_log2 = static_cast<float>(bmm1_scale * 6.0 * 1.4426950408889634);
  const float out_scale = static_cast<float>(bmm2_scale * 6.0 / 448.0);
  auto* partials = reinterpret_cast<float*>(workspace);

  auto attn = cake_small_sdsa_tc::device::kernel_kf_small_cake_sdsa_tc;
  SetMaxDynamicSmem(reinterpret_cast<const void*>(attn), kSmemBytes, device);
  attn<<<static_cast<unsigned>(R * splits), 512, kSmemBytes, stream>>>(
      Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int>(positions), Ptr<int>(block_table),
      partials, Ptr<__nv_bfloat16>(out), rows, table_width, splits, keys, tiles, scale_log2,
      out_scale);
  CheckCuda(cudaGetLastError(), "small attention launch");
  if (splits == 1) return;

  // Programmatic dependent launch: the combine CTAs start early and wait for the split grid.
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(R * 32), 1, 1);
  config.blockDim = dim3(128, 1, 1);
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  uint32_t* out_words = Ptr<uint32_t>(out);
  CheckCuda(cudaLaunchKernelEx(&config,
                               cake_small_sdsa_combine::device::kernel_kf_small_cake_sdsa_combine,
                               splits, out_scale, partials, out_words),
            "small combine launch");
}
