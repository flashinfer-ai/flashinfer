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
// sm_90a "prefill" (Cake): three kernels per pass. sdsa_union builds, per quad (G = 128 / H
// consecutive rows of a request), the tile stream of the union of its rows' keys; sdsa_convert
// converts every page of the pass's block-table rows to FP8 into the workspace (512 B per token);
// sdsa_attn, one CTA per SM, runs each quad's two halves of G / 2 rows over its tile stream (wgmma
// M = G / 2 rows x H heads = 64). The union and attention kernels come in H = 32, 16 and 8 (4, 8
// and 16 rows per quad, sdsa_*_h<H>, with a head count nh <= H): a call of nh query heads runs on
// the smallest H >= nh that fills the SMs, so tensor parallel shards pack more rows per MMA instead
// of padding heads. Calls of exactly 32 heads run the campaign's kernels (sdsa_union, sdsa_attn),
// about 1% faster than sdsa_*_h32.
//
// prefill_fp8 runs over an FP8 E4M3 KV cache ([pages, 64, 512]: K then V per token), whose token
// rows are what the conversion writes: no conversion, the union kernel emits each key's cache slot
// (through the block table) and the attention kernel reads the cache.
//
// A pass converts the pages of as many whole requests as the workspace holds with their quads'
// tile streams. A request too large for that is converted alone, then its rows run in chunks of
// as many quads as the rest of the workspace holds.
#include <algorithm>

#include "../../common.cuh"
#include "cake_generated/sdsa_attn_device.cuh"
#include "cake_generated/sdsa_attn_h16_device.cuh"
#include "cake_generated/sdsa_attn_h32_device.cuh"
#include "cake_generated/sdsa_attn_h8_device.cuh"
#include "cake_generated/sdsa_convert_device.cuh"
#include "cake_generated/sdsa_union_device.cuh"
#include "cake_generated/sdsa_union_h16_device.cuh"
#include "cake_generated/sdsa_union_h32_device.cuh"
#include "cake_generated/sdsa_union_h8_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int64_t kTopK = 2048;
constexpr int64_t kConvertedTokenBytes = 512;  // FP8 K then V
constexpr int kAttnSmem = 230400;
// Query rows of one launch: the attention kernel's output offsets (row x 4096 words) are int.
constexpr int64_t kMaxLaunchRows = 1 << 19;

// The union and attention kernels of one head count H.
struct Variant {
  int64_t heads;
  int64_t mask_bytes;  // bytes of a key's row mask (G bits)
  const void* union_kernel;
  unsigned union_threads;
  int union_smem;
  const void* attn;  // takes the call's head count nh <= heads last (not kExact32)
  int64_t quad_rows() const { return 128 / heads; }
  // keys of a quad's stream
  int64_t quad_keys() const { return (quad_rows() * kTopK / 64 + 2) * 64; }
};

#define SDSA_PREFILL_VARIANT(H, mask_bytes, union_threads, union_smem)                          \
  {H,                                                                                           \
   mask_bytes,                                                                                  \
   reinterpret_cast<const void*>(cake_sdsa_union_h##H::device::kernel_kf_cake_sdsa_union_h##H), \
   union_threads,                                                                               \
   union_smem,                                                                                  \
   reinterpret_cast<const void*>(cake_sdsa_attn_h##H::device::kernel_kf_cake_sdsa_attn_h##H)}
// Union threads and shared memory as exported (THREADS, SMEM_TOTAL of sdsa_union_h<H>.cuh).
const Variant kVariants[] = {SDSA_PREFILL_VARIANT(32, 1, 512, 42368),
                             SDSA_PREFILL_VARIANT(16, 1, 512, 83840),
                             SDSA_PREFILL_VARIANT(8, 2, 1024, 199808)};
#undef SDSA_PREFILL_VARIANT
// 32 heads, no nh argument (an extra launch argument is not read).
const Variant kExact32 = {
    32,  1,     reinterpret_cast<const void*>(cake_sdsa_union::device::kernel_kf_cake_sdsa_union),
    512, 42368, reinterpret_cast<const void*>(cake_sdsa_attn::device::kernel_kf_cake_sdsa_attn)};

// The kernels of a call of nh heads and B requests of `rows` rows: the smallest H >= nh whose quads
// fill about every SM (at least 3/4 of them); fewer, longer quads leave SMs idle (H100: 8 heads
// at 1024 rows, 64 quads of 16 rows, ran 0.58x the 32-head kernel with disjoint keys).
const Variant& VariantOf(int64_t nh, int64_t B, int64_t rows, int sms) {
  if (nh == 32) return kExact32;
  for (int i = 2; i > 0; --i) {
    const Variant& v = kVariants[i];
    if (nh <= v.heads && 4 * B * ((rows + v.quad_rows() - 1) / v.quad_rows()) >= 3 * sms) return v;
  }
  return kVariants[0];
}

struct Scratch {
  uint8_t* converted;
  unsigned* union_keys;
  uint8_t* row_masks;
  int* tiles;
};

// Bytes of the converted pages of `requests` requests and the tile streams of `quads` quads, and
// their places from `base` (s == nullptr: sizes only).
int64_t Carve(const Variant& v, char* base, int64_t requests, int64_t request_bytes, int64_t quads,
              Scratch* s) {
  const int64_t sizes[] = {requests * request_bytes, quads * v.quad_keys() * 4,
                           quads * v.quad_keys() * v.mask_bytes, quads * 4};
  int64_t offsets[4];
  int64_t offset = 0;
  for (int i = 0; i < 4; ++i) {
    offsets[i] = offset;
    offset += AlignUp(sizes[i]);
  }
  if (s != nullptr) {
    *s = {reinterpret_cast<uint8_t*>(base + offsets[0]),
          reinterpret_cast<unsigned*>(base + offsets[1]),
          reinterpret_cast<uint8_t*>(base + offsets[2]), reinterpret_cast<int*>(base + offsets[3])};
  }
  return offset;
}
}  // namespace

// Requests of up to 128K tokens, with tile streams for 64 quads of 32 heads per launch (fewer of
// the larger streams of 16 and 8 heads: their rows run in more chunks).
int64_t prefill_workspace_bytes() {
  return Carve(kVariants[0], nullptr, 1, 2048 * 64 * kConvertedTokenBytes, 64, nullptr);
}
// FP8: the tile streams of 64 quads of 32 heads
int64_t prefill_fp8_workspace_bytes() { return Carve(kVariants[0], nullptr, 0, 0, 64, nullptr); }

namespace {
void RunPrefill(TensorView query, TensorView kv_cache, TensorView positions, TensorView block_table,
                double bmm1_scale, double bmm2_scale, TensorView out, char* workspace,
                int64_t workspace_bytes, bool fp8) {
  const int64_t R = query.size(0);
  const int64_t B = block_table.size(0);
  const int64_t table_width = block_table.size(1);
  const int64_t rows = R / B;
  const int64_t nh = query.size(1);
  const int device = query.device().device_id;
  const int sms = SmCount(device);
  const Variant& v = VariantOf(nh, B, rows, sms);
  const int64_t quad_rows = v.quad_rows();
  const int64_t quads_per_request = (rows + quad_rows - 1) / quad_rows;
  const int64_t request_bytes = fp8 ? 0 : table_width * 64 * kConvertedTokenBytes;
  int Lp = static_cast<int>(table_width * 64);
  char* scratch = workspace;
  const int64_t budget = workspace_bytes;
  TVM_FFI_CHECK(Carve(v, nullptr, 1, request_bytes, 1, nullptr) <= budget, ValueError)
      << "the sm_90a prefill kernel needs a workspace of at least "
      << Carve(v, nullptr, 1, request_bytes, 1, nullptr) << " bytes for a block table of "
      << table_width << " pages, got " << workspace_bytes;
  // The union kernel loads positions 16 bytes at a time.
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(Ptr<int>(positions)) % 16 == 0, ValueError)
      << "the sm_90a prefill kernel needs positions at a 16-byte aligned address";

  const cudaStream_t stream = Stream(device);
  SetMaxDynamicSmem(v.attn, kAttnSmem, device);
  if (v.union_smem > 48 * 1024) SetMaxDynamicSmem(v.union_kernel, v.union_smem, device);
  // Stock arithmetic: NVFP4 K and V are RN_E4M3(value / 6), so the scores and the output take the 6
  // back; the scores are in the log2 domain, and l sums 448 p.
  const double kv_scale = fp8 ? 1.0 : 6.0;
  const float score_scale = static_cast<float>(bmm1_scale * kv_scale * 1.4426950408889634);
  const float out_scale = static_cast<float>(bmm2_scale * kv_scale);
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;

  // The conversion does not read the union's outputs: launched behind the union (PDL), it waits for
  // it only at its end. Launched after anything else, it waits for it (it reads kv_cache).
  auto convert = [&](const Scratch& s, int64_t first_request, int64_t requests, bool behind_union) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(requests * table_width));
    cfg.blockDim = dim3(256);
    cfg.stream = stream;
    cfg.attrs = behind_union ? pdl : nullptr;
    cfg.numAttrs = behind_union ? 1 : 0;
    CheckCuda(cudaLaunchKernelEx(
                  &cfg, cake_sdsa_convert::device::kernel_kf_cake_sdsa_convert,
                  Ptr<uint8_t>(kv_cache), Ptr<int>(block_table) + first_request * table_width,
                  reinterpret_cast<unsigned*>(s.converted), static_cast<int>(table_width)),
              "prefill convert launch");
  };
  // Rows [first_row, first_row + requests * request_rows) of the call, as `requests` requests of
  // `request_rows` rows over the converted pages in s.
  // The generated union kernels need the block table arguments to emit FP8 cache slots.
  auto union_of = [&](Scratch s, int64_t first_row, int64_t requests, int64_t request_rows) {
    const int64_t quads = requests * ((request_rows + quad_rows - 1) / quad_rows);
    int* first_positions = Ptr<int>(positions) + first_row * kTopK;
    int rows_arg = static_cast<int>(request_rows);
    const int* bt_arg = fp8 ? Ptr<int>(block_table) + (first_row / rows) * table_width : nullptr;
    int tw_arg = static_cast<int>(table_width);
    void* args[] = {&first_positions, &s.union_keys, &s.row_masks, &s.tiles,
                    &rows_arg,        &Lp,           &bt_arg,      &tw_arg};
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(quads));
    cfg.blockDim = dim3(v.union_threads);
    cfg.dynamicSmemBytes = v.union_smem;
    cfg.stream = stream;
    CheckCuda(cudaLaunchKernelExC(&cfg, v.union_kernel, args), "prefill union launch");
  };
  // The attention waits for the kernel before it (the conversion, or the union) by PDL.
  auto attend = [&](Scratch s, int64_t first_row, int64_t requests, int64_t request_rows) {
    const int64_t quads = requests * ((request_rows + quad_rows - 1) / quad_rows);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(std::min<int64_t>(quads, sms)));
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = kAttnSmem;
    cfg.stream = stream;
    cfg.attrs = pdl;
    cfg.numAttrs = 1;
    // query and out rows of nh heads: 64 (FP8) and 128 (BF16) u32 words per head
    unsigned* q_arg = Ptr<unsigned>(query) + first_row * nh * 64;
    unsigned* out_arg = Ptr<unsigned>(out) + first_row * nh * 128;
    int rows_arg = static_cast<int>(request_rows);
    int quads_arg = static_cast<int>(quads);
    int nh_arg = static_cast<int>(nh);
    float score_arg = score_scale, out_scale_arg = out_scale;
    uint8_t* kv_arg = fp8 ? Ptr<uint8_t>(kv_cache) : s.converted;
    void* args[] = {&q_arg,    &kv_arg,    &s.union_keys, &s.row_masks, &s.tiles,       &out_arg,
                    &rows_arg, &quads_arg, &Lp,           &score_arg,   &out_scale_arg, &nh_arg};
    CheckCuda(cudaLaunchKernelExC(&cfg, v.attn, args), "prefill attention launch");
  };

  // Whole requests per pass, with all their quads (a pass's segments are aligned once, so n
  // requests take at most n times one request's bytes).
  const int64_t per_request = Carve(v, nullptr, 1, request_bytes, quads_per_request, nullptr);
  const int64_t requests = std::min({B, budget / per_request, kMaxLaunchRows / rows});
  if (requests > 0) {
    for (int64_t b = 0; b < B; b += requests) {
      const int64_t n = std::min(requests, B - b);
      Scratch s;
      Carve(v, scratch, n, request_bytes, n * quads_per_request, &s);
      union_of(s, b * rows, n, rows);
      if (!fp8) convert(s, b, n, true);
      attend(s, b * rows, n, rows);
    }
    return;
  }
  // One request at a time, its rows in chunks of whole quads.
  int64_t chunk_quads = std::min(quads_per_request, kMaxLaunchRows / quad_rows);
  while (chunk_quads > 1 && Carve(v, nullptr, 1, request_bytes, chunk_quads, nullptr) > budget) {
    chunk_quads = (chunk_quads + 1) / 2;
  }
  const int64_t chunk_rows = chunk_quads * quad_rows;
  Scratch s;
  Carve(v, scratch, 1, request_bytes, chunk_quads, &s);
  for (int64_t b = 0; b < B; ++b) {
    if (!fp8) convert(s, b, 1, false);
    for (int64_t r = 0; r < rows; r += chunk_rows) {
      const int64_t n = std::min(chunk_rows, rows - r);
      union_of(s, b * rows + r, 1, n);
      attend(s, b * rows + r, 1, n);
    }
  }
}

}  // namespace

void prefill_run_sized(TensorView query, TensorView kv_cache, TensorView positions,
                       TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                       char* workspace, int64_t workspace_bytes) {
  RunPrefill(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
             workspace_bytes, false);
}

void prefill_fp8_run_sized(TensorView query, TensorView kv_cache, TensorView positions,
                           TensorView block_table, double bmm1_scale, double bmm2_scale,
                           TensorView out, char* workspace, int64_t workspace_bytes) {
  RunPrefill(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
             workspace_bytes, true);
}

void prefill_fp8_run(TensorView query, TensorView kv_cache, TensorView positions,
                     TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                     char* workspace) {
  prefill_fp8_run_sized(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out,
                        workspace, prefill_fp8_workspace_bytes());
}

void prefill_run(TensorView query, TensorView kv_cache, TensorView positions,
                 TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                 char* workspace) {
  prefill_run_sized(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
                    prefill_workspace_bytes());
}
