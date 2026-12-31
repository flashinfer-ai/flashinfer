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
// sm_103a "large": a CTA takes 4 rows of a request and attends to the union of their keys once.
// While the groups of 4 rows underfill the SMs, a cluster of 2 or 4 CTAs splits each group's keys.
#include <cuda_bf16.h>

#include "../../common.cuh"
#include "cake_generated/sdsa_attn_c1_device.cuh"
#include "cake_generated/sdsa_attn_c2_device.cuh"
#include "cake_generated/sdsa_attn_c4_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int kSmemBytes = 223744;  // + the 2 KiB table of the NVFP4 conversion
constexpr int kThreads = 288;
}  // namespace

int64_t large_workspace_bytes() { return 0; }

void large_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
               double bmm1_scale, double bmm2_scale, TensorView out, char* /*workspace*/) {
  // The kernel packs a selected key as page * 64 + token in 28 bits (row bits above).
  TVM_FFI_CHECK(kv_cache.size(0) <= (int64_t{1} << 22), ValueError)
      << "the large kernel addresses at most 2^22 cache pages, got " << kv_cache.size(0);
  const int device = query.device().device_id;
  const int batch = static_cast<int>(block_table.size(0));
  const int table_width = static_cast<int>(block_table.size(1));
  const int rows = static_cast<int>(query.size(0) / batch);
  const int groups_per_req = (rows + 3) / 4;
  // The stock arithmetic. K and V dequantize to E4M3 as e * sf / 6, so both scales take the 6.
  // Scores enter exp2 as s * |bmm1_scale| * 6 * log2(e); a negative scale flips the sign of Q.
  // Against the exact running max, 448 p = exp2(x + log2(448)) with p <= 1 is rounded to E4M3 for
  // the PV MMA and summed unrounded (l), so the output is acc * bmm2_scale * 6 / l.
  float scale_log2 =
      static_cast<float>((bmm1_scale < 0 ? -bmm1_scale : bmm1_scale) * 6.0 * 1.4426950408889634);
  if (!(scale_log2 >= 1e-30f)) scale_log2 = 1e-30f;
  const int neg_q = bmm1_scale < 0 ? 1 : 0;
  const float out_scale = static_cast<float>(bmm2_scale * 6.0);
  cudaStream_t stream = Stream(device);

  auto c1 = cake_large_sdsa_attn_c1::device::kernel_kf_large_cake_sdsa_attn_c1;
  auto c2 = cake_large_sdsa_attn_c2::device::kernel_kf_large_cake_sdsa_attn_c2;
  auto c4 = cake_large_sdsa_attn_c4::device::kernel_kf_large_cake_sdsa_attn_c4;
  // One CTA per SM: split each group's key range over a cluster while the groups underfill the SMs.
  const int sms = SmCount(device);
  const int groups = batch * groups_per_req;
  const int cluster = groups * 4 <= sms ? 4 : groups * 2 <= sms ? 2 : 1;
  auto kernel = cluster == 4 ? c4 : cluster == 2 ? c2 : c1;
  SetMaxDynamicSmem(reinterpret_cast<const void*>(kernel), kSmemBytes, device);
  // The kernels carry their cluster shape (__cluster_dims__), so a plain launch forms the clusters.
  kernel<<<groups * cluster, kThreads, kSmemBytes, stream>>>(
      Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int32_t>(positions),
      Ptr<int32_t>(block_table), Ptr<__nv_bfloat16>(out), rows, table_width, cluster,
      groups_per_req, scale_log2, out_scale, neg_q);
  CheckCuda(cudaGetLastError(), "large launch");
}
