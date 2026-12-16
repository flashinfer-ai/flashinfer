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
// sm_103a "mtp0": each query row on its own, its 2048 keys split over up to 16 CTAs, then a
// combine kernel merges the splits' partial outputs.
#include <cuda_bf16.h>

#include "../../common.cuh"
#include "cake_generated/attn_device.cuh"
#include "cake_generated/combine_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int64_t kMaxUnits = 300;  // (row, key split) units the partial outputs hold
constexpr int kSmemBytes = 107904;
constexpr int64_t kPartOBytes = AlignUp(sizeof(__nv_bfloat16) * kMaxUnits * 32 * 256);
constexpr int64_t kPartMlBytes = AlignUp(sizeof(float) * kMaxUnits * 64);
}  // namespace

int64_t mtp0_workspace_bytes() { return kPartOBytes + kPartMlBytes; }

// lse: optional [rows, 32] fp32 base-2 log-sum-exp of the scaled scores (-inf: no key);
// lengths: optional [rows] int32 count of valid keys (they come first in positions), so the
// kernel skips the tiles past it.
void mtp0_run_lse(TensorView query, TensorView kv_cache, TensorView positions,
                  TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                  char* workspace, float* lse, int* lengths) {
  const int64_t R = query.size(0);
  const int64_t B = block_table.size(0);
  const int rows = static_cast<int>(R / B);
  const int device = query.device().device_id;
  cudaStream_t stream = Stream(device);
  auto attn = cake_mtp0_attn::device::kernel_kf_mtp0_cake_attn;
  SetMaxDynamicSmem(reinterpret_cast<const void*>(attn), kSmemBytes, device);
  auto* part_o = reinterpret_cast<__nv_bfloat16*>(workspace);
  auto* part_ml = reinterpret_cast<float*>(workspace + kPartOBytes);

  // Number of key splits per row: the largest power of two <= 16 such that all R * splits CTAs
  // are resident at once (two per SM) and fit in the partials. The kernel divides each row's
  // valid keys (`lengths`, else all 2048) among them in chunks of whole 128-key tiles; a
  // split with no keys contributes (max -inf, sum 0) to the combine, as before.
  const int64_t resident = 2 * static_cast<int64_t>(SmCount(device));
  int splits = 16;
  while (splits > 1 && (R * splits > kMaxUnits || R * splits > resident)) splits /= 2;
  const int keys_per_split = 2048 / splits;
  const float log2e = 1.4426950408889634f;
  // The stock path's arithmetic: the K and V tiles hold the cache values / 6, and P is
  // RN_E4M3(448 p) with p <= 1.
  const float qk_scale_log2 = static_cast<float>(bmm1_scale) * 6.0f * log2e;
  const float out_scale = static_cast<float>(bmm2_scale) * 6.0f / 448.0f;

  attn<<<static_cast<unsigned>(R * splits), 256, kSmemBytes, stream>>>(
      Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int>(positions), Ptr<int>(block_table),
      part_o, part_ml, Ptr<__nv_bfloat16>(out), rows, static_cast<int>(block_table.size(1)), splits,
      keys_per_split, qk_scale_log2, out_scale, lse, lengths);
  CheckCuda(cudaGetLastError(), "mtp0 attention launch");
  if (splits == 1) return;

  // Programmatic dependent launch: the combine grid starts while the attention grid runs.
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(R * 16), 1, 1);
  config.blockDim = dim3(64, 1, 1);
  config.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  __nv_bfloat16* out_ptr = Ptr<__nv_bfloat16>(out);
  CheckCuda(cudaLaunchKernelEx(&config, cake_mtp0_combine::device::kernel_kf_mtp0_cake_combine,
                               part_o, part_ml, out_ptr, splits, out_scale, lse),
            "mtp0 combine launch");
}

void mtp0_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
              double bmm1_scale, double bmm2_scale, TensorView out, char* workspace) {
  mtp0_run_lse(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
               nullptr, nullptr);
}
