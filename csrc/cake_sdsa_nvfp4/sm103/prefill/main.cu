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
// sm_103a "prefill": for each group of 4 rows of a request, the union of their keys against the
// group's 128 query rows (4 rows x 32 heads), with the keys converted to FP8 once per call
// (union_tc05.cuh). The keys of as many whole requests as the workspace holds are converted per
// pass (prefill_run_sized; prefill_workspace_bytes() holds one request of up to 256K tokens). A
// call whose block table is wider than the workspace covers runs the previous union kernel
// (cake_generated/), which converts each group's keys itself and needs no workspace.
#include "../../common.cuh"
#include "cake_generated/sdsa_launch.cuh"
#include "cake_generated/sdsa_union_launch.cuh"
#include "union_tc05.cuh"

using namespace flashinfer::sdsa_nvfp4;

int64_t prefill_workspace_bytes() { return prefill_tc05::kWorkspaceBytes; }

void prefill_run_sized(TensorView query, TensorView kv_cache, TensorView positions,
                       TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                       char* workspace, int64_t workspace_bytes) {
  const int64_t R = query.size(0);
  const int64_t B = block_table.size(0);
  const int64_t table_width = block_table.size(1);
  const int64_t rows = R / B;
  // Stock arithmetic: K and V are RN_E4M3(value / 6), so the scores and the output take the 6
  // back; P is RN_E4M3(448 p) with p <= 1 against the exact running max.
  const float scale_log2 = static_cast<float>(bmm1_scale * 6.0 * 1.4426950408889634);
  const int64_t key_capacity = prefill_tc05::KeyCapacity(workspace_bytes);
  if (prefill_tc05::Fits(table_width, key_capacity)) {
    // The row sum is of the unrounded 448 p, so the output scale has no 1/448.
    const int device = query.device().device_id;
    SetMaxDynamicSmem(reinterpret_cast<const void*>(prefill_tc05::UnionKernel),
                      prefill_tc05::SMEM_UNION, device);
    SetMaxDynamicSmem(reinterpret_cast<const void*>(prefill_tc05::AttnKernel),
                      prefill_tc05::SMEM_ATTN, device);
    prefill_tc05::Run(Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int>(positions),
                      Ptr<int>(block_table), B, rows, table_width, scale_log2,
                      static_cast<float>(bmm2_scale * 6.0), Ptr<__nv_bfloat16>(out), workspace,
                      key_capacity, SmCount(device), Stream(device));
    return;
  }
  // The row sum is of the unrounded p, so the output also divides by 448.
  const int64_t groups_per_request = (rows + 3) / 4;
  const float out_scale = static_cast<float>(bmm2_scale * 6.0 / 448.0);
  cake_prefill_sdsa_union::Launch(
      positions, block_table, out, static_cast<int32_t>(rows), static_cast<int32_t>(table_width),
      static_cast<int32_t>(groups_per_request), B * groups_per_request, 1, 1);
  cake_prefill_sdsa::Launch(query, kv_cache, positions, block_table, out,
                            static_cast<int32_t>(rows), static_cast<int32_t>(table_width),
                            static_cast<int32_t>(groups_per_request), scale_log2, out_scale,
                            B * groups_per_request, 1, 1);
}

// The tcgen05 path (workspace-resident FP8 keys) with the base-2 LSE [B * rows, 32] fp32 written
// to lse (-inf and a zero output for a row without keys); false when the call does not fit it.
bool prefill_run_lse(TensorView query, TensorView kv_cache, TensorView positions,
                     TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                     char* workspace, int64_t workspace_bytes, float* lse) {
  const int64_t B = block_table.size(0);
  const int64_t table_width = block_table.size(1);
  const int64_t key_capacity = prefill_tc05::KeyCapacity(workspace_bytes);
  if (!prefill_tc05::Fits(table_width, key_capacity)) return false;
  const float scale_log2 = static_cast<float>(bmm1_scale * 6.0 * 1.4426950408889634);
  const int device = query.device().device_id;
  SetMaxDynamicSmem(reinterpret_cast<const void*>(prefill_tc05::UnionKernel),
                    prefill_tc05::SMEM_UNION, device);
  SetMaxDynamicSmem(reinterpret_cast<const void*>(prefill_tc05::AttnKernel),
                    prefill_tc05::SMEM_ATTN, device);
  prefill_tc05::Run(Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int>(positions),
                    Ptr<int>(block_table), B, query.size(0) / B, table_width, scale_log2,
                    static_cast<float>(bmm2_scale * 6.0), Ptr<__nv_bfloat16>(out), workspace,
                    key_capacity, SmCount(device), Stream(device), lse);
  return true;
}

void prefill_run(TensorView query, TensorView kv_cache, TensorView positions,
                 TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                 char* workspace) {
  prefill_run_sized(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
                    prefill_workspace_bytes());
}
