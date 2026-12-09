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
// sm_90a "small" (CUDA, from a Kernel Factory campaign): the fastest choice for decode calls of
// few query rows. Two kernels, chosen by shape: per row (attn_per_row.cu: one warpgroup CTA per
// row and key split, 3 CTAs per SM) for 1 row per request with up to 16 or over 128 requests,
// and for calls of up to 8 query rows; otherwise warp-specialized (attn.cu: converter warpgroups
// convert each key once into shared memory for consumer warpgroups; rows of a request share their
// keys for 2-4 rows from 32 requests). Small calls split keys over CTAs and merge in a second
// kernel.
#include "../../common.cuh"
#include "../scratch.cuh"

using namespace flashinfer::sdsa_nvfp4;

size_t sdsa1_scratch_floats(int R);
void sdsa1_launch(const void* q, const void* kv, const int* pos, const int* bt, void* out,
                  float* scratch, int R, int B, int table_width, int nh, float bmm1, float bmm2,
                  cudaStream_t stream);
size_t sdsa_scratch_words(int R, int B, int table_width);
void sdsa_launch(const void* q, const void* kv, const int* pos, const int* bt, void* out,
                 uint32_t* scratch, int R, int B, int table_width, int nh, float bmm1, float bmm2,
                 cudaStream_t stream);

namespace {
// Holds the split partials of every per-row call, and those and the key lists of every
// warp-specialized call of up to 512 query rows.
constexpr int64_t kScratchBytes = 32 << 20;
// The warp-specialized kernel packs page indices into 22 bits.
constexpr int64_t kMaxWarpSpecializedPages = 1 << 22;

bool WarpSpecialized(int B, int rows) { return rows == 1 ? B > 16 && B <= 128 : B * rows > 8; }
}  // namespace

int64_t small_workspace_bytes() { return sm90::kCounterBytes + kScratchBytes; }

void small_run_sized(TensorView query, TensorView kv_cache, TensorView positions,
                     TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                     char* workspace, int64_t workspace_bytes) {
  const int R = static_cast<int>(query.size(0));
  const int B = static_cast<int>(block_table.size(0));
  const int table_width = static_cast<int>(block_table.size(1));
  const int nh = static_cast<int>(query.size(1));
  const int64_t budget = workspace_bytes - sm90::kCounterBytes;
  // Calls the warp-specialized kernel cannot take (more pages than it indexes, more key lists than
  // the workspace holds) run per row, whose scratch kScratchBytes always holds.
  const bool warp_specialized =
      WarpSpecialized(B, R / B) && kv_cache.size(0) <= kMaxWarpSpecializedPages &&
      4 * static_cast<int64_t>(sdsa_scratch_words(R, B, table_width)) <= budget;
  char* scratch = workspace + sm90::kCounterBytes;
  const cudaStream_t stream = Stream(query.device().device_id);
  const float bmm1 = static_cast<float>(bmm1_scale);
  const float bmm2 = static_cast<float>(bmm2_scale);
  if (warp_specialized) {
    sdsa_launch(Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int>(positions),
                Ptr<int>(block_table), Ptr<uint8_t>(out), reinterpret_cast<uint32_t*>(scratch), R,
                B, table_width, nh, bmm1, bmm2, stream);
  } else {
    sdsa1_launch(Ptr<uint8_t>(query), Ptr<uint8_t>(kv_cache), Ptr<int>(positions),
                 Ptr<int>(block_table), Ptr<uint8_t>(out), reinterpret_cast<float*>(scratch), R, B,
                 table_width, nh, bmm1, bmm2, stream);
  }
  CheckCuda(cudaGetLastError(), "small launch");
}

void small_run(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
               double bmm1_scale, double bmm2_scale, TensorView out, char* workspace) {
  small_run_sized(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
                  small_workspace_bytes());
}
