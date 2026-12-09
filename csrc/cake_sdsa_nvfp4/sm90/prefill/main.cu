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
// sm_90a "prefill" (Cake): three kernels per pass. sdsa_union builds, per quad (4 consecutive rows
// of a request), the tile stream of the union of its rows' keys; sdsa_convert converts every page
// of the pass's block-table rows to FP8 into the workspace (512 B per token); sdsa_attn, one CTA
// per SM, runs each quad's two row pairs over its tile stream (wgmma).
//
// A pass converts the pages of as many whole requests as the workspace holds with their quads'
// tile streams. A request too large for that is converted alone, then its rows run in chunks of
// as many quads as the rest of the workspace holds.
#include <algorithm>

#include "../../common.cuh"
#include "../scratch.cuh"
#include "cake_generated/sdsa_attn_device.cuh"
#include "cake_generated/sdsa_convert_device.cuh"
#include "cake_generated/sdsa_union_device.cuh"

using namespace flashinfer::sdsa_nvfp4;

namespace {
constexpr int kQuadRows = 4;
constexpr int64_t kTopK = 2048;
constexpr int64_t kQueryWords = 32 * 256 / 4;  // u32 words of a query row (FP8)
constexpr int64_t kOutWords = 32 * 256 / 2;    // u32 words of an output row (BF16)
constexpr int64_t kMaxQuadKeys = 130 * 64;     // keys of a quad's tile stream
constexpr int64_t kConvertedTokenBytes = 512;  // FP8 K then V
constexpr int kUnionSmem = 42368;
constexpr int kAttnSmem = 230400;
// Query rows of one launch: the attention kernel's output offsets (row x 4096 words) are int.
constexpr int64_t kMaxLaunchRows = 1 << 19;
// Requests of up to 128K tokens, with tile streams for 64 quads per launch.
constexpr int64_t kMinScratchBytes = AlignUp(2048 * 64 * kConvertedTokenBytes) +
                                     AlignUp(64 * kMaxQuadKeys * 4) + AlignUp(64 * kMaxQuadKeys) +
                                     AlignUp(64 * 4);

struct Scratch {
  uint8_t* converted;
  unsigned* union_keys;
  uint8_t* row_masks;
  int* tiles;
};

// Bytes of the converted pages of `requests` requests and the tile streams of `quads` quads, and
// their places from `base` (s == nullptr: sizes only).
int64_t Carve(char* base, int64_t requests, int64_t request_bytes, int64_t quads, Scratch* s) {
  const int64_t sizes[] = {requests * request_bytes, quads * kMaxQuadKeys * 4, quads * kMaxQuadKeys,
                           quads * 4};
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

int64_t prefill_workspace_bytes() { return sm90::kCounterBytes + kMinScratchBytes; }

void prefill_run_sized(TensorView query, TensorView kv_cache, TensorView positions,
                       TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                       char* workspace, int64_t workspace_bytes) {
  const int64_t R = query.size(0);
  const int64_t B = block_table.size(0);
  const int64_t table_width = block_table.size(1);
  const int64_t rows = R / B;
  const int64_t quads_per_request = (rows + kQuadRows - 1) / kQuadRows;
  const int64_t request_bytes = table_width * 64 * kConvertedTokenBytes;
  const int Lp = static_cast<int>(table_width * 64);
  char* scratch = workspace + sm90::kCounterBytes;
  const int64_t budget = workspace_bytes - sm90::kCounterBytes;
  TVM_FFI_CHECK(Carve(nullptr, 1, request_bytes, 1, nullptr) <= budget, ValueError)
      << "the sm_90a prefill kernel needs a workspace of at least "
      << sm90::kCounterBytes + Carve(nullptr, 1, request_bytes, 1, nullptr)
      << " bytes for a block table of " << table_width << " pages, got " << workspace_bytes;
  // The union kernel loads positions 16 bytes at a time.
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(Ptr<int>(positions)) % 16 == 0, ValueError)
      << "the sm_90a prefill kernel needs positions at a 16-byte aligned address";

  const int device = query.device().device_id;
  const cudaStream_t stream = Stream(device);
  auto attn = cake_sdsa_attn::device::kernel_kf_cake_sdsa_attn;
  SetMaxDynamicSmem(reinterpret_cast<const void*>(attn), kAttnSmem, device);
  const int sms = SmCount(device);
  // Stock arithmetic: K and V are RN_E4M3(value / 6), so the scores and the output take the 6
  // back; the scores are in the log2 domain, and l sums 448 p.
  const float score_scale = static_cast<float>(bmm1_scale * 6.0 * 1.4426950408889634);
  const float out_scale = static_cast<float>(bmm2_scale * 6.0);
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
  auto union_of = [&](const Scratch& s, int64_t first_row, int64_t requests, int64_t request_rows) {
    const int64_t quads = requests * ((request_rows + kQuadRows - 1) / kQuadRows);
    cake_sdsa_union::device::
        kernel_kf_cake_sdsa_union<<<static_cast<unsigned>(quads), 512, kUnionSmem, stream>>>(
            Ptr<int>(positions) + first_row * kTopK, s.union_keys, s.row_masks, s.tiles,
            static_cast<int>(request_rows), Lp);
    CheckCuda(cudaGetLastError(), "prefill union launch");
  };
  // The attention waits for the kernel before it (the conversion, or the union) by PDL.
  auto attend = [&](const Scratch& s, int64_t first_row, int64_t requests, int64_t request_rows) {
    const int64_t quads = requests * ((request_rows + kQuadRows - 1) / kQuadRows);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(std::min<int64_t>(quads, sms)));
    cfg.blockDim = dim3(384);
    cfg.dynamicSmemBytes = kAttnSmem;
    cfg.stream = stream;
    cfg.attrs = pdl;
    cfg.numAttrs = 1;
    CheckCuda(cudaLaunchKernelEx(&cfg, attn, Ptr<unsigned>(query) + first_row * kQueryWords,
                                 s.converted, s.union_keys, s.row_masks, s.tiles,
                                 Ptr<unsigned>(out) + first_row * kOutWords,
                                 static_cast<int>(request_rows), static_cast<int>(quads), Lp,
                                 score_scale, out_scale),
              "prefill attention launch");
  };

  // Whole requests per pass, with all their quads (a pass's segments are aligned once, so n
  // requests take at most n times one request's bytes).
  const int64_t per_request = Carve(nullptr, 1, request_bytes, quads_per_request, nullptr);
  const int64_t requests = std::min({B, budget / per_request, kMaxLaunchRows / rows});
  if (requests > 0) {
    for (int64_t b = 0; b < B; b += requests) {
      const int64_t n = std::min(requests, B - b);
      Scratch s;
      Carve(scratch, n, request_bytes, n * quads_per_request, &s);
      union_of(s, b * rows, n, rows);
      convert(s, b, n, true);
      attend(s, b * rows, n, rows);
    }
    return;
  }
  // One request at a time, its rows in chunks of whole quads.
  int64_t chunk_quads = std::min(quads_per_request, kMaxLaunchRows / kQuadRows);
  while (chunk_quads > 1 && Carve(nullptr, 1, request_bytes, chunk_quads, nullptr) > budget) {
    chunk_quads = (chunk_quads + 1) / 2;
  }
  const int64_t chunk_rows = chunk_quads * kQuadRows;
  Scratch s;
  Carve(scratch, 1, request_bytes, chunk_quads, &s);
  for (int64_t b = 0; b < B; ++b) {
    convert(s, b, 1, false);
    for (int64_t r = 0; r < rows; r += chunk_rows) {
      const int64_t n = std::min(chunk_rows, rows - r);
      union_of(s, b * rows + r, 1, n);
      attend(s, b * rows + r, 1, n);
    }
  }
}

void prefill_run(TensorView query, TensorView kv_cache, TensorView positions,
                 TensorView block_table, double bmm1_scale, double bmm2_scale, TensorView out,
                 char* workspace) {
  prefill_run_sized(query, kv_cache, positions, block_table, bmm1_scale, bmm2_scale, out, workspace,
                    prefill_workspace_bytes());
}
