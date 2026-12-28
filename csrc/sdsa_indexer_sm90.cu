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
// The SDSA indexer's NVFP4 kernels on sm_90a (flashinfer.sdsa): the select sweep
// (indexer_threshold_select) and the scorer (indexer_scores, see score_kernel). Both keep the
// Triton kernels' arithmetic, so their scores equal Triton's bit for bit: E2M1 values times E4M3
// scales are exact in FP16, and the MMAs add the products in FP32 in the same order.
//
// Select sweep: a CTA scores a 128-row query tile against its run of 128-key steps of the tile's
// request and keeps, per row, the keys above the row's threshold (candidates) and the keys
// neither above nor below it (ties). One CTA per SM, 640 threads:
// - warpgroup 4 (the producer) copies each step's raw keys by cp.async into a per-thread ring and
//   decodes them to FP16 into a ring of swizzled shared stages;
// - warpgroups 0 to 3 (the consumers) take alternate steps: warpgroup g scores query rows
//   64 (g % 2) to 64 (g % 2) + 63 against the steps of parity g / 2 with wgmma m64n128k16, then
//   selects from the scores.
//
// Selection, as SM10x: a thread holds 32 scores of each of its two rows, as a 32-bit mask per
// class. The four threads of a row add their counts in a quad scan, one atomic add per row and
// step reserves the row's slots. The stores read selected scores from shared memory.
#include <cooperative_groups.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "tvm_ffi_utils.h"

namespace {

namespace cg = cooperative_groups;

constexpr int kRows = 128;                // query rows per tile
constexpr int kKeys = 128;                // keys per step: two pages
constexpr int kPage = 64;                 // keys per page
constexpr int kPacked = 64;               // bytes of E2M1 values per key or query
constexpr int kScales = 8;                // E4M3 scales per key or query
constexpr int kStages = 3;                // shared stages of decoded keys
constexpr int kAhead = 2;                 // steps of raw keys a producer thread has in flight
constexpr int kRawChunks = 5;             // a raw key: four 16-byte chunks, then its scales
constexpr int kMaxRun = 512;              // the most steps a CTA runs (its page indices are staged)
constexpr int kOperandBytes = 128 * 256;  // 128 rows of 128 FP16 values
constexpr int kThreads = 640;             // four consumer warpgroups and the producer
constexpr int kValues = 32;               // a consumer thread's scores per row and step
constexpr int kStagedStride = kValues * 4 + 8;  // a row's scores per consumer thread, padded
constexpr int kStagedBytes = 512 * kStagedStride;
constexpr int kRawRingBytes = kAhead * kRawChunks * 128 * 16;
constexpr int kPageTableBytes = 2 * kMaxRun * 4;
constexpr int kBins = 256;       // the repair's radix digits: 8 bits, 4 passes
constexpr int kRepairRun = 256;  // the most steps of a repair item (16-bit shared counts)
constexpr int kMaxTiles = 1024;  // the most query tiles the repair lists
constexpr int kInfoInts = 8;     // an item's step count, first step and per-warp ends
constexpr int kRepairSharedBytes = (1 + kStages) * kOperandBytes + kStagedBytes + kRawRingBytes +
                                   kPageTableBytes + 2 * kStages * 8 +
                                   (kInfoInts + kRows + kMaxTiles) * 4 + 1024;
static_assert(kRows * kBins * 2 <= kStagedBytes, "a tile's 16-bit histograms fill the staging");
constexpr int kSelectSharedBytes = kRepairSharedBytes - kMaxTiles * sizeof(int);
static_assert(kRepairSharedBytes <= 227 * 1024, "shared memory");

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void bar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count));
}

__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(bar)) : "memory");
}

__device__ __forceinline__ void bar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred done;\nwait:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra wait;\n}\n" ::"r"(smem_addr(bar)),
      "r"(parity)
      : "memory");
}

// Offset of 16-byte chunk `chunk` (0-15) of row `row` in an operand of 128 rows of 128 FP16
// values: two K halves of 128-byte rows, with the 128-byte swizzle wgmma reads.
__device__ __forceinline__ uint32_t swizzled(int row, int chunk) {
  return (chunk >> 3) * (128 * 128) + row * 128 + (((chunk & 7) ^ (row & 7)) << 4);
}

// A K-major operand descriptor with the 128-byte swizzle: 8-row groups 1024 bytes apart. The
// low word holds the address / 16 (shared addresses are below 2**18: no carry into bit 16), so
// adding offset / 16 to it moves the descriptor.
__device__ __forceinline__ uint32_t descriptor_low(uint32_t addr) {
  return (addr >> 4) | (1u << 16);
}

__device__ __forceinline__ uint64_t descriptor(uint32_t low) {
  return static_cast<uint64_t>(low) | (uint64_t{1024 >> 4} << 32) | (uint64_t{1} << 62);
}

// Eight NVFP4 values (four bytes, low nibble first) times their scales (FP16 pairs of E4M3 scales
// times 2**6: `first` for bytes 0 and 1, `second` for bytes 2 and 3) to four FP16 pairs in order.
// An E2M1 code s e1 e0 m is the E4M3 code s 0 0 e1 e0 m 0 0 times 2**6, so the FP8 conversion
// decodes it.
__device__ __forceinline__ uint4 decode8(uint32_t packed, uint32_t first_scale,
                                         uint32_t second_scale) {
  const uint32_t low = ((packed & 0x07070707u) << 2) | ((packed & 0x08080808u) << 4);
  const uint32_t high = ((packed & 0x70707070u) >> 2) | (packed & 0x80808080u);
  const uint32_t first = __byte_perm(low, high, 0x5140);
  const uint32_t second = __byte_perm(low, high, 0x7362);
  uint4 out;
  asm("{\n.reg .b16 a, b, c, d;\n"
      "mov.b32 {a, b}, %4;\n"
      "mov.b32 {c, d}, %5;\n"
      "cvt.rn.f16x2.e4m3x2 %0, a;\n"
      "cvt.rn.f16x2.e4m3x2 %1, b;\n"
      "cvt.rn.f16x2.e4m3x2 %2, c;\n"
      "cvt.rn.f16x2.e4m3x2 %3, d;\n"
      "mul.rn.f16x2 %0, %0, %6;\n"
      "mul.rn.f16x2 %1, %1, %6;\n"
      "mul.rn.f16x2 %2, %2, %7;\n"
      "mul.rn.f16x2 %3, %3, %7;\n}\n"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "r"(first), "r"(second), "r"(first_scale), "r"(second_scale));
  return out;
}

// An E4M3 scale byte times 2**6 as an FP16 pair (exact: at most 28672, at least 2**-3 if not 0).
__device__ __forceinline__ uint32_t scale_pair(uint32_t byte) {
  uint32_t out;
  const uint32_t sixty_four = 0x54005400u;
  asm("{\n.reg .b16 s;\ncvt.u16.u32 s, %1;\n"
      "cvt.rn.f16x2.e4m3x2 %0, s;\n"
      "mul.rn.f16x2 %0, %0, %2;\n}\n"
      : "=r"(out)
      : "r"(byte * 0x0101u), "r"(sixty_four));
  return out;
}

// Half a key or query row (values 64h to 64h + 63): 32 bytes of values and 4 scale bytes.
struct Half {
  uint4 packed[2];
  uint32_t scales;
};

__device__ __forceinline__ Half load_half(const uint8_t* values, const uint8_t* scales, int h) {
  Half half;
  const uint4* v = reinterpret_cast<const uint4*>(values) + 2 * h;
  half.packed[0] = __ldg(v);
  half.packed[1] = __ldg(v + 1);
  half.scales = __ldg(reinterpret_cast<const uint32_t*>(scales) + h);
  return half;
}

// Decode half h of row r into an operand: 16-byte chunks 8h to 8h + 7.
__device__ __forceinline__ void store_half(uint8_t* operand, int r, int h, const Half& half) {
  const uint32_t* words = reinterpret_cast<const uint32_t*>(half.packed);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t scale = scale_pair((half.scales >> (8 * s)) & 0xFF);
#pragma unroll
    for (int w = 2 * s; w < 2 * s + 2; ++w) {
      *reinterpret_cast<uint4*>(operand + swizzled(r, 8 * h + w)) = decode8(words[w], scale, scale);
    }
  }
}

__device__ __forceinline__ void wgmma_m64n128k16(float (&d)[64], uint64_t a, uint64_t b,
                                                 int accumulate) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, "
      "%20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, "
      "%38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, "
      "%56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
        "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]),
        "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
        "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]),
        "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]),
        "+f"(d[63])
      : "l"(a), "l"(b), "r"(accumulate));
}

// Keeps the compiler from moving accumulator reads or writes across wgmma fences and waits.
__device__ __forceinline__ void fence_operands(float (&d)[64]) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

struct Params {
  const uint8_t* query;
  const uint8_t* query_scales;
  const uint8_t* keys;
  const uint8_t* key_scales;
  int64_t key_page_stride, key_row_stride, scale_page_stride;
  const int32_t* row_ends;
  const int32_t* tile_requests;
  const int32_t* block_table;
  int64_t block_table_stride;
  float* thresholds;
  int32_t* counters;
  int64_t* pairs;
  int64_t slots_per_row;
  int32_t key_rows, workers, ties, dense;
  // The repair's: a flag per query tile (zero outside the repair), each row's slot range.
  int32_t* arrivals;
  int32_t* ranges;
  int32_t rows, tiles;
};

// A row's keys to sweep: none for a row of at most `dense` keys (all its keys are its Top-K).
__device__ __forceinline__ int row_end(const Params& p, int64_t row) {
  const int end = min(p.row_ends[row], p.key_rows);
  return end <= p.dense ? 0 : end;
}

// Reserve slots for a class's selected keys of a thread's two rows (masks[h], with counters
// counter[h]) and return the thread's first slot of each. The row's four threads add their counts
// (both rows packed in one word) in a quad scan, and one atomic add per row reserves them.
// `overlap` runs while the atomic adds are in flight.
template <typename Overlap>
__device__ __forceinline__ void reserve(const uint32_t (&masks)[2], int quad,
                                        int32_t* const (&counter)[2], int (&slot)[2],
                                        Overlap overlap) {
  const uint32_t count = __popc(masks[0]) | (__popc(masks[1]) << 16);
  uint32_t inclusive = count;
#pragma unroll
  for (int offset = 1; offset < 4; offset <<= 1) {
    const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, inclusive, offset, 4);
    if (quad >= offset) inclusive += other;
  }
  const uint32_t total = __shfl_sync(0xFFFFFFFFu, inclusive, 3, 4);
  int base[2] = {0, 0};
  if (quad == 3) {
    if (total & 0xFFFF) base[0] = atomicAdd(counter[0], static_cast<int>(total & 0xFFFF));
    if (total >> 16) base[1] = atomicAdd(counter[1], static_cast<int>(total >> 16));
  }
  overlap();
  const uint32_t before = inclusive - count;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    slot[h] =
        __shfl_sync(0xFFFFFFFFu, base[h], 3, 4) + static_cast<int>((before >> (16 * h)) & 0xFFFF);
  }
}

__device__ __forceinline__ void stage_pair(uint32_t addr, float x, float y) {
  asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(addr), "f"(x), "f"(y) : "memory");
}

__device__ __forceinline__ float staged_score(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(addr));
  return v;
}

// Store a class's selected keys of one row from its staged scores (bit b of `mask` is the score
// at staged + 4b, of key key0 + 8 * (b / 2) + b % 2) in its slots from `slot`: candidates at
// ties + slot below `capacity`, ties at ties - 1 - slot below `ties`. Two keys per iteration (the
// loop is latency-bound), from the highest bit.
template <bool kTies>
__device__ __forceinline__ void store_keys(uint32_t mask, int slot, uint32_t staged,
                                           float threshold, int key0, int64_t* row_pairs,
                                           int capacity, int ties) {
  int stored = min(__popc(mask), max((kTies ? ties : capacity) - slot, 0));
  constexpr int kStep = kTies ? -1 : 1;
  uint2* out = reinterpret_cast<uint2*>(row_pairs + (kTies ? ties - 1 - slot : ties + slot));
  const float twice = threshold + threshold;
  // (key, score): the score's distance above the threshold where exact (Sterbenz), as SM10x.
  auto next = [&]() {
    const int b = 31 - __clz(mask);
    mask ^= 1u << b;
    float score = staged_score(staged + 4 * b);
    if (score <= twice) score -= threshold;
    return make_uint2(static_cast<uint32_t>(key0 + 8 * (b >> 1) + (b & 1)), __float_as_uint(score));
  };
#pragma unroll 1
  for (; stored >= 2; stored -= 2, out += 2 * kStep) {
    const uint2 first = next(), second = next();
    out[0] = first;
    out[kStep] = second;
  }
  if (stored) out[0] = next();
}

// Score b (0-31) of row half h of a thread's accumulator: key 8 * (b / 2) + 2 * quad + b % 2.
__device__ __forceinline__ float score(const float (&acc)[64], int h, int b) {
  return acc[4 * (b >> 1) + 2 * h + (b & 1)];
}

// mask * 2 + (threshold < v): the sign of threshold - v, shifted in (FADD and SHF). Exact: the
// rounded difference keeps the sign and is 0 only when equal (no flush to zero). Equal values and
// NaN give 0 (not above).
__device__ __forceinline__ uint32_t shift_in_above(uint32_t mask, float threshold, float v) {
  uint32_t out;
  asm("{\n.reg .f32 d;\nsub.f32 d, %1, %2;\nshf.l.wrap.b32 %0, d, %3, 1;\n}\n"
      : "=r"(out)
      : "f"(threshold), "f"(v), "r"(mask));
  return out;
}

// seen or (v == threshold or either is NaN): neither above nor below, in one FSETP.
__device__ __forceinline__ bool tie_or(bool seen, float v, float threshold) {
  uint32_t out;
  asm("{\n.reg .pred p, q;\nsetp.ne.u32 q, %1, 0;\nsetp.equ.or.f32 p, %2, %3, q;\nselp.u32 %0, 1, "
      "0, p;\n}\n"
      : "=r"(out)
      : "r"(static_cast<uint32_t>(seen)), "f"(v), "f"(threshold));
  return out != 0;
}

// Select from one step's scores: accumulator element 4j + 2h + c is row half h's key
// 8j + 2 * quad + c of the step. A row's scores with a selected key are staged in the thread's
// row of shared memory, score b at byte 4b (rows 8 bytes apart in banks: no conflicts).
__device__ __forceinline__ void select_step(const float (&acc)[64], int key_base, int quad,
                                            const float (&threshold)[2], const int (&end)[2],
                                            const int64_t (&row)[2], uint32_t staged,
                                            const Params& p) {
  const int capacity = static_cast<int>(p.slots_per_row) - p.ties;
  uint32_t above[2] = {0, 0}, tied[2] = {0, 0};
  bool tie_seen = false;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    // Canonicalize -0 before using the subtraction's sign to classify scores.
    const float mask_threshold = __fadd_rn(threshold[h], 0.0f);
#pragma unroll
    for (int b = kValues - 1; b >= 0; --b) {
      above[h] = shift_in_above(above[h], mask_threshold, score(acc, h, b));
      tie_seen = tie_or(tie_seen, score(acc, h, b), threshold[h]);
    }
  }
  // Ties (equal, or NaN) are rare: their masks only when a thread of the warp has one.
  const bool any_tie = __any_sync(0xFFFFFFFFu, tie_seen);
  if (any_tie) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int b = 0; b < kValues; ++b) {
        const float v = score(acc, h, b);
        tied[h] |= static_cast<uint32_t>(!(threshold[h] < v) && !(v < threshold[h])) << b;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int limit = end[h] - key_base - 2 * quad;
    if (limit < kKeys - 6) {  // a thread's keys span 122 of the step's 128
      uint32_t valid = 0;
#pragma unroll
      for (int b = 0; b < kValues; ++b) {
        valid |= static_cast<uint32_t>(8 * (b >> 1) + (b & 1) < limit) << b;
      }
      above[h] &= valid;
      tied[h] &= valid;
    }
  }
  int32_t* const counter[2] = {p.counters + 2 * row[0], p.counters + 2 * row[1]};
  int32_t* const tie_counter[2] = {counter[0] + 1, counter[1] + 1};
  int slot[2], tie_slot[2];
  // Half h's scores to the staged row (half 0 while the slot reservation is in flight).
  auto stage = [&](int h) {
#pragma unroll
    for (int j = 0; j < kValues / 2; ++j) {
      stage_pair(staged + 8 * j, acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
    }
  };
  if (any_tie) reserve(tied, quad, tie_counter, tie_slot, [] {});  // after `valid`, as the counts
  reserve(above, quad, counter, slot, [&] {
    if ((above[0] | tied[0]) != 0) stage(0);
  });
  const int key0 = key_base + 2 * quad;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    // Skip stores if no selected key has a slot to fill.
    const bool fill_above = above[h] != 0 && slot[h] < capacity;
    if (!fill_above && !(any_tie && tied[h] != 0 && tie_slot[h] < p.ties)) continue;
    if (h == 1) stage(1);
    int64_t* row_pairs = p.pairs + row[h] * p.slots_per_row;
    store_keys<false>(above[h], slot[h], staged, threshold[h], key0, row_pairs, capacity, p.ties);
    if (any_tie) {
      store_keys<true>(tied[h], tie_slot[h], staged, threshold[h], key0, row_pairs, capacity,
                       p.ties);
    }
  }
}

// Shared memory of the select and repair kernels.
struct Smem {
  uint8_t* query;
  uint8_t* stages;
  uint8_t* staged;  // select: the consumer threads' staged scores; count: 16-bit histograms
  uint8_t* raw;
  int32_t* page_table;
  uint64_t* full;
  uint64_t* empty;
  int* info;     // an item's step count and first step, then 4 warps' largest row ends
  int* row_end;  // each row's keys in the item (0 for a row it skips)
  int* tiles;    // the repair's missed query tiles, in order
};

__device__ __forceinline__ Smem carve(uint8_t* raw_shared) {
  Smem s;
  uint8_t* shared = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw_shared) + 1023) &
                                               ~uintptr_t{1023});
  s.query = shared;
  s.stages = shared + kOperandBytes;
  s.staged = s.stages + kStages * kOperandBytes;
  s.raw = s.stages + kStages * kOperandBytes + kStagedBytes;
  s.page_table = reinterpret_cast<int32_t*>(s.raw + kRawRingBytes);
  s.full = reinterpret_cast<uint64_t*>(s.page_table + 2 * kMaxRun);
  s.empty = s.full + kStages;
  s.info = reinterpret_cast<int*>(s.empty + kStages);
  s.row_end = s.info + kInfoInts;
  s.tiles = s.row_end + kRows;
  return s;
}

// All 640 threads, from the producer's and the consumers' separate code paths alike.
__device__ __forceinline__ void cta_sync() { asm volatile("barrier.sync 0;" ::: "memory"); }

// The four consumer warpgroups only.
__device__ __forceinline__ void consumers_sync() {
  asm volatile("barrier.sync 1, 512;" ::: "memory");
}

__device__ __forceinline__ void init_barriers(const Smem& s) {
  if (threadIdx.x == 0) {
    for (int stage = 0; stage < kStages; ++stage) {
      bar_init(s.full + stage, 128);
      bar_init(s.empty + stage, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
}

// Set up an item, by the consumers: worker `worker` of `workers` on query tile `job`, over the
// steps of the rows it keeps (row_keys(row) of their keys, 0 to skip a row). Stores the rows'
// ends, the item's step count and first step (info[0] and info[1], for the producer), the step
// run's page indices and the decoded query tile. Returns the step count.
template <typename RowKeys>
__device__ __forceinline__ int setup_item(const Params& p, const Smem& s, int job, int worker,
                                          int workers, RowKeys row_keys) {
  const int thread = threadIdx.x;
  const int64_t first_row = static_cast<int64_t>(job) * kRows;
  if (thread < kRows) {
    const int end = row_keys(first_row + thread);
    s.row_end[thread] = end;
    const int most = __reduce_max_sync(0xFFFFFFFFu, end);
    if (thread % 32 == 0) s.info[4 + thread / 32] = most;
  }
  consumers_sync();
  const int job_end = max(max(s.info[4], s.info[5]), max(s.info[6], s.info[7]));
  const int job_steps = (job_end + kKeys - 1) / kKeys;
  const int run = (job_steps + workers - 1) / workers;
  const int first = worker * run;
  const int count = max(0, min(run, job_steps - first));
  if (thread == 0) {
    s.info[0] = count;
    s.info[1] = first;
  }
  if (count > 0) {
    const int32_t* pages =
        p.block_table + static_cast<int64_t>(p.tile_requests[job]) * p.block_table_stride;
    // Pages at or past the rows' keys read page 0.
    for (int j = thread; j < 2 * count; j += 512) {
      const int page = 2 * first + j;
      s.page_table[j] = page * kPage < job_end ? pages[page] : 0;
    }
    if (thread < 2 * kRows) {
      const int r = thread % kRows, h = thread / kRows;
      const Half half = load_half(p.query + (first_row + r) * kPacked,
                                  p.query_scales + (first_row + r) * kScales, h);
      store_half(s.query, r, h, half);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  return count;
}

// The producer's part of an item: thread (h, n) decodes key n of each of the item's `count`
// steps, loading the next steps' raw keys first. Steps are numbered from `step0` across items
// (the stages' phases).
__device__ __forceinline__ void produce_item(const Params& p, const Smem& s, int count, int step0) {
  const int n = threadIdx.x - 512;
  // Raw bytes go by cp.async, kAhead - 1 steps ahead, to a ring of kAhead slots of kRawChunks
  // planes; plane c < 4 holds the 128 threads' 16-byte chunks c side by side, and plane 4 their
  // 8 scale bytes (no bank conflicts).
  const uint32_t ring = smem_addr(s.raw) + 16 * n;
  const uint8_t* values = p.keys + (n % kPage) * p.key_row_stride;
  const uint8_t* scales = p.key_scales + (n % kPage) * kScales;
  auto fetch = [&](int i) {
    if (i < count) {
      const int64_t block = s.page_table[2 * i + n / kPage];
      const uint32_t slot = ring + (i % kAhead) * kRawChunks * 2048;
      const uint8_t* src = values + block * p.key_page_stride;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(slot + 2048 * c),
                     "l"(src + 16 * c)
                     : "memory");
      }
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(slot - 8 * n + 2048 * 4),
                   "l"(scales + block * p.scale_page_stride)
                   : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < kAhead - 1; ++i) fetch(i);
  for (int i = 0; i < count; ++i) {
    fetch(i + kAhead - 1);
    asm volatile("cp.async.wait_group %0;" ::"n"(kAhead - 1) : "memory");
    const uint8_t* slot = s.raw + (i % kAhead) * kRawChunks * 2048 + 16 * n;
    const uint2 scales = *reinterpret_cast<const uint2*>(slot - 8 * n + 2048 * 4);
    Half halves[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      halves[h].packed[0] = *reinterpret_cast<const uint4*>(slot + 2048 * (2 * h));
      halves[h].packed[1] = *reinterpret_cast<const uint4*>(slot + 2048 * (2 * h + 1));
      halves[h].scales = h == 0 ? scales.x : scales.y;
    }
    const int step = step0 + i, stage = step % kStages;
    if (step >= kStages) bar_wait(s.empty + stage, ((step / kStages) & 1) ^ 1);
    store_half(s.stages + stage * kOperandBytes, n, 0, halves[0]);
    store_half(s.stages + stage * kOperandBytes, n, 1, halves[1]);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_arrive(s.full + stage);
  }
}

// A missed row's repair state in its slots, as int32: the histogram of its keys' next digit in
// the range of its prefix, the prefix, the count of its keys above that range, and whether its
// threshold is final.
constexpr int kMissed = -2;  // -1 is the public dense-row sentinel
constexpr int kPrefix = kBins, kAbove = kBins + 1, kResolved = kBins + 2, kStateInts = kBins + 4;

__device__ __forceinline__ int32_t* row_state(const Params& p, int64_t row) {
  return reinterpret_cast<int32_t*>(p.pairs + row * p.slots_per_row);
}

// A sparse row with a NaN threshold needs repair because every key ties.
// A row that fits gets its range; a row that misses gets range start kMissed.
__device__ __forceinline__ bool classify_row(const Params& p, int64_t r) {
  const int capacity = static_cast<int>(p.slots_per_row) - p.ties;
  const int end = min(p.row_ends[r], p.key_rows);
  if (end <= p.dense) {
    p.ranges[r] = -1;
    p.ranges[p.rows + r] = end;
    return false;
  }
  const int above = __ldcg(p.counters + 2 * r), tied = __ldcg(p.counters + 2 * r + 1);
  const int rank = min(end, p.ties);
  if (above <= capacity && above + min(tied, p.ties) >= rank &&
      (tied == 0 || !isnan(__ldcg(p.thresholds + r)))) {
    p.ranges[r] = p.ties - min(tied, p.ties);
    p.ranges[p.rows + r] = p.ties + min(above, capacity);
    return false;
  }
  p.ranges[r] = kMissed;
  return true;
}

// End of a sweep 0 CTA, by the consumers (with the repair): the last CTA of query tile `job` to
// arrive classifies its rows, zeroes the repair state of those that miss, and leaves
// arrivals[job] -1 if one misses, else 0.
__device__ __forceinline__ void arrive(const Params& p, const Smem& s, int job) {
  consumers_sync();  // the CTA's counter atomics, ordered before the release by the barrier
  if (threadIdx.x == 0) {
    int before;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(before)
                 : "l"(p.arrivals + job)
                 : "memory");
    s.info[2] = before == p.workers - 1;
  }
  consumers_sync();
  if (!s.info[2]) return;
  const int64_t first_row = static_cast<int64_t>(job) * kRows;
  if (threadIdx.x < kRows) {
    const bool missed = classify_row(p, first_row + threadIdx.x);
    s.row_end[threadIdx.x] = missed;
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, missed);
    if (threadIdx.x % 32 == 0) s.info[4 + threadIdx.x / 32] = ballot != 0;
  }
  consumers_sync();
  if (!(s.info[4] | s.info[5] | s.info[6] | s.info[7])) {
    if (threadIdx.x == 0) p.arrivals[job] = 0;
    return;
  }
  // int2: a row's slots are 8-byte aligned (any slot count).
  for (int i = threadIdx.x; i < kRows * (kStateInts / 2); i += 512) {
    const int r = i / (kStateInts / 2);
    if (s.row_end[r]) {
      reinterpret_cast<int2*>(row_state(p, first_row + r))[i % (kStateInts / 2)] = make_int2(0, 0);
    }
  }
  if (threadIdx.x == 0) p.arrivals[job] = -1;
}

// A score's bits, flipped so that their unsigned order is float order, and back.
__device__ __forceinline__ uint32_t ordered(float v) {
  const uint32_t bits = __float_as_uint(v + 0.f);
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

__device__ __forceinline__ float from_ordered(uint32_t o) {
  return __uint_as_float(o ^ ((o >> 31) ? 0x80000000u : 0xFFFFFFFFu));
}

// Count one step's keys of a thread's two rows by their digit of pass kPass, for those whose
// higher digits equal the row's prefix, in 16-bit counts of a tile's rows' histograms (row r's
// digits 2w and 2w + 1 in word 128r + (w ^ r % 32): rows in different banks).
template <int kPass>
__device__ __forceinline__ void count_step(const float (&acc)[64], int key_base, int quad,
                                           const int (&end)[2], const uint32_t (&prefix)[2],
                                           const int (&local)[2], uint32_t hist) {
  constexpr int kShift = 24 - 8 * kPass;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int limit = end[h] - key_base - 2 * quad;
    if (limit <= 0) continue;
    const bool whole = limit >= kKeys - 6;  // a thread's keys span 122 of the step's 128
    const uint32_t row_hist = hist + local[h] * (kBins * 2);
    const uint32_t swizzle = local[h] % 32;
#pragma unroll
    for (int b = 0; b < kValues; ++b) {
      const uint32_t o = ordered(score(acc, h, b));
      bool in_range = true;
      if constexpr (kPass > 0) in_range = (o ^ prefix[h]) >> (kShift + 8) == 0;
      if (in_range && (whole || 8 * (b >> 1) + (b & 1) < limit)) {
        const uint32_t digit = (o >> kShift) & (kBins - 1);
        asm volatile("red.shared.add.u32 [%0], %1;" ::"r"(row_hist + 4 * ((digit >> 1) ^ swizzle)),
                     "r"(1u << ((digit & 1) << 4))
                     : "memory");
      }
    }
  }
}

// The consumers' part of an item (warpgroup g: rows 64 (g % 2) to 64 (g % 2) + 63, the item's
// steps of parity g / 2; a thread holds rows r and r + 8). kPass 0 to 3 counts, -1 selects.
template <int kPass>
__device__ __forceinline__ void consume_item(const Params& p, const Smem& s, int job, int count,
                                             int first, int step0) {
  constexpr bool kCount = kPass >= 0;
  const int thread = threadIdx.x;
  const int group = thread / 128, warp = (thread / 32) % 4, lane = thread % 32;
  const int quad = lane % 4;
  int local[2], end[2];
  int64_t row[2];
  float threshold[2];
  uint32_t prefix[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    local[h] = 64 * (group % 2) + 16 * warp + lane / 4 + 8 * h;
    row[h] = static_cast<int64_t>(job) * kRows + local[h];
    end[h] = s.row_end[local[h]];
    threshold[h] = 0.f;
    prefix[h] = 0;
    if (end[h] > 0) {
      if constexpr (kCount) {
        prefix[h] = static_cast<uint32_t>(__ldcg(row_state(p, row[h]) + kPrefix));
      } else {
        threshold[h] = __ldcg(p.thresholds + row[h]);
      }
    }
  }
  const uint32_t query_low = descriptor_low(smem_addr(s.query) + (group % 2) * 64 * 128);
  const uint32_t keys_low = descriptor_low(smem_addr(s.stages));
  const uint32_t staged = smem_addr(s.staged) + thread * kStagedStride;
  float acc[64] = {};  // fence_operands reads it before the first wgmma
  for (int i = group / 2; i < count; i += 2) {
    const int step = step0 + i, stage = step % kStages;
    bar_wait(s.full + stage, (step / kStages) & 1);
    fence_operands(acc);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t stage_low = keys_low + stage * (kOperandBytes >> 4);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t offset = ((k >> 2) * (128 * 128) + (k & 3) * 32) >> 4;
      wgmma_m64n128k16(acc, descriptor(query_low + offset), descriptor(stage_low + offset), k > 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    fence_operands(acc);
    bar_arrive(s.empty + stage);
    if constexpr (kCount) {
      count_step<kPass>(acc, (first + i) * kKeys, quad, end, prefix, local, smem_addr(s.staged));
    } else {
      select_step(acc, (first + i) * kKeys, quad, threshold, end, row, staged, p);
    }
  }
}

__global__ void __launch_bounds__(kThreads, 1) select_kernel(const Params p) {
  extern __shared__ uint8_t raw_shared[];
  const Smem s = carve(raw_shared);
  init_barriers(s);
  __syncthreads();
  if (threadIdx.x >= 512) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    cta_sync();
    if (s.info[0] > 0) produce_item(p, s, s.info[0], 0);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
  const int count =
      setup_item(p, s, blockIdx.x, blockIdx.y, p.workers, [&](int64_t r) { return row_end(p, r); });
  cta_sync();
  if (count > 0) consume_item<-1>(p, s, blockIdx.x, count, s.info[1], 0);
  if (p.arrivals != nullptr) arrive(p, s, blockIdx.x);
}

// The repair (indexer._select_sm90), a cooperative launch of one CTA per SM after sweep 0,
// which classified the rows and flagged the query tiles with a row that misses.
//
// A row misses if its candidates overflow their slots, or with its ties fall short of
// rank = min(end, ties). Its rank-th largest score is radix-selected over all its keys, 8 bits
// per pass: each pass sweeps the missed rows' query tiles again (their steps split over all
// CTAs), counts their keys in the range of the row's prefix by the next digit in shared memory,
// and adds the counts to the row's histogram in its slots. A warp per row then picks the digit
// of the rank-th key. As soon as the keys at or above the picked digit's range fit the
// candidate slots, the row's threshold goes just below that range; after 4 passes, at the
// rank-th score. A last sweep selects the missed rows again, and their ranges are stored.

// The flagged query tiles in order in s.tiles; returns their count (the same in every CTA).
__device__ __forceinline__ int list_missed(const Params& p, const Smem& s) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int total = 0;
  for (int base = 0; base < p.tiles; base += kThreads) {
    const int tile = base + threadIdx.x;
    const bool missed = tile < p.tiles && __ldcg(p.arrivals + tile) != 0;
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, missed);
    if (lane == 0) s.row_end[warp] = __popc(ballot);
    __syncthreads();
    int before = total;
    for (int w = 0; w < kThreads / 32; ++w) {
      if (w == warp) before = total;
      total += s.row_end[w];
    }
    if (missed) s.tiles[before + __popc(ballot & ((1u << lane) - 1))] = tile;
    __syncthreads();
  }
  return total;
}

// Add an item's shared counts to its rows' histograms, and zero them.
__device__ __forceinline__ void flush_histograms(const Params& p, const Smem& s, int job) {
  uint32_t* hist = reinterpret_cast<uint32_t*>(s.staged);
  for (int w = threadIdx.x; w < kRows * kBins / 2; w += 512) {
    const uint32_t word = hist[w];
    if (word == 0) continue;
    hist[w] = 0;
    const int local = w / (kBins / 2);
    const int bin = 2 * ((w % (kBins / 2)) ^ (local % 32));
    int32_t* counts = row_state(p, static_cast<int64_t>(job) * kRows + local);
    if (word & 0xFFFF) atomicAdd(counts + bin, static_cast<int>(word & 0xFFFF));
    if (word >> 16) atomicAdd(counts + bin + 1, static_cast<int>(word >> 16));
  }
}

// After count pass `pass`, a consumer warp per unresolved missed row (lane l: bins 8l to
// 8l + 7) picks the digit of its rank-th key, the highest with that many keys at or above it,
// and zeroes the histogram.
__device__ __forceinline__ void choose_digits(const Params& p, const Smem& s, int missed,
                                              int pass) {
  const int capacity = static_cast<int>(p.slots_per_row) - p.ties;
  const int lane = threadIdx.x % 32, warps = gridDim.x * 16;
  for (int j = blockIdx.x * 16 + threadIdx.x / 32; j < missed * kRows; j += warps) {
    const int64_t r = static_cast<int64_t>(s.tiles[j / kRows]) * kRows + j % kRows;
    int32_t* state = row_state(p, r);
    if (__ldcg(p.ranges + r) != kMissed || __ldcg(state + kResolved)) continue;
    int2* lanes = reinterpret_cast<int2*>(state) + 4 * lane;  // 8-byte aligned slots
    int bins[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int2 pair = __ldcg(lanes + i);
      bins[2 * i] = pair.x;
      bins[2 * i + 1] = pair.y;
    }
    const uint32_t prefix = static_cast<uint32_t>(__ldcg(state + kPrefix));
    const int above = __ldcg(state + kAbove);
    const int rank = min(min(p.row_ends[r], p.key_rows), p.ties) - above;
    int suffix = 0;  // the keys in this lane's bins and higher ones
#pragma unroll
    for (int i = 0; i < 8; ++i) suffix += bins[i];
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int other = __shfl_down_sync(0xFFFFFFFFu, suffix, offset);
      if (lane + offset < 32) suffix += other;
    }
    int reach = 0, at_or_above = 0, in_bin = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {  // bin 8 lane + i: `suffix` keys at or above it
      if (suffix >= rank) {
        ++reach;
        at_or_above = suffix;
        in_bin = bins[i];
      }
      suffix -= bins[i];
    }
    const int digit = max(__reduce_add_sync(0xFFFFFFFFu, reach) - 1, 0);
    at_or_above = __shfl_sync(0xFFFFFFFFu, at_or_above, digit / 8);
    in_bin = __shfl_sync(0xFFFFFFFFu, in_bin, digit / 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) lanes[i] = make_int2(0, 0);
    const uint32_t value = prefix | (static_cast<uint32_t>(digit) << (24 - 8 * pass));
    float threshold = from_ordered(value);
    bool resolved = pass == 3;
    if (!resolved && above + at_or_above <= capacity && value > 0) {
      // Just below the digit's range: its keys and those above it are the candidates.
      threshold = from_ordered(value - 1);
      resolved = !isnan(threshold);
    }
    if (lane == 0) {
      if (resolved) {
        p.thresholds[r] = threshold;
        p.counters[2 * r] = 0;
        p.counters[2 * r + 1] = 0;
        state[kResolved] = 1;
      } else {
        state[kPrefix] = static_cast<int32_t>(value);
        state[kAbove] = above + at_or_above - in_bin;
      }
    }
  }
}

// After the last sweep: the missed rows' ranges, and the flags cleared.
__device__ __forceinline__ void finish(const Params& p, const Smem& s, int missed) {
  const int capacity = static_cast<int>(p.slots_per_row) - p.ties;
  const int stride = gridDim.x * 512;
  for (int j = blockIdx.x * 512 + threadIdx.x; j < missed * kRows; j += stride) {
    const int64_t r = static_cast<int64_t>(s.tiles[j / kRows]) * kRows + j % kRows;
    if (__ldcg(p.ranges + r) != kMissed) continue;
    const int above = __ldcg(p.counters + 2 * r), tied = __ldcg(p.counters + 2 * r + 1);
    p.ranges[r] = p.ties - min(tied, p.ties);
    p.ranges[p.rows + r] = p.ties + min(above, capacity);
  }
  for (int m = blockIdx.x * 512 + threadIdx.x; m < missed; m += stride) p.arrivals[s.tiles[m]] = 0;
}

__global__ void __launch_bounds__(kThreads, 1) repair_kernel(const Params p) {
  extern __shared__ uint8_t raw_shared[];
  const Smem s = carve(raw_shared);
  cg::grid_group grid = cg::this_grid();
  const int missed = list_missed(p, s);
  if (missed == 0) return;
  init_barriers(s);
  for (int i = threadIdx.x; i < kStagedBytes / 16; i += kThreads) {
    reinterpret_cast<int4*>(s.staged)[i] = make_int4(0, 0, 0, 0);
  }
  __syncthreads();
  // Workers per missed tile: all CTAs, and at most kRepairRun steps each.
  const int steps = (p.key_rows + kKeys - 1) / kKeys;
  const int workers =
      max((steps + kRepairRun - 1) / kRepairRun, max(1, static_cast<int>(gridDim.x) / missed));
  const int items = missed * workers;
  int step0 = 0;
  // Passes 0 to 3 count, pass 4 selects.
  if (threadIdx.x >= 512) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    for (int pass = 0; pass <= 4; ++pass) {
      for (int i = blockIdx.x; i < items; i += gridDim.x) {
        cta_sync();
        cta_sync();
        const int count = s.info[0];
        produce_item(p, s, count, step0);
        step0 += count;
      }
      grid.sync();
      if (pass < 4) grid.sync();
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
  for (int pass = 0; pass <= 4; ++pass) {
    for (int i = blockIdx.x; i < items; i += gridDim.x) {
      const int job = s.tiles[i / workers];
      cta_sync();  // the previous item is done with the shared memory
      const int count = setup_item(p, s, job, i % workers, workers, [&](int64_t r) {
        const bool live =
            __ldcg(p.ranges + r) == kMissed && (pass == 4 || !__ldcg(row_state(p, r) + kResolved));
        return live ? min(p.row_ends[r], p.key_rows) : 0;
      });
      cta_sync();
      const int first = s.info[1];
      switch (pass) {
        case 0:
          consume_item<0>(p, s, job, count, first, step0);
          break;
        case 1:
          consume_item<1>(p, s, job, count, first, step0);
          break;
        case 2:
          consume_item<2>(p, s, job, count, first, step0);
          break;
        case 3:
          consume_item<3>(p, s, job, count, first, step0);
          break;
        default:
          consume_item<-1>(p, s, job, count, first, step0);
      }
      if (pass < 4) {
        consumers_sync();
        if (count > 0) flush_histograms(p, s, job);
      }
      step0 += count;
    }
    grid.sync();
    if (pass < 4) {
      choose_digits(p, s, missed, pass);
      grid.sync();
    } else {
      finish(p, s, missed);
    }
  }
}

// The decode scorer: scores of groups of 1 to 8 query rows against their request's paged keys,
// with the Triton scorer's arithmetic. Put 16 keys in A and up to 8 queries in B so no MMA
// computes a second, unused half of the query tile. Keep Triton's K order for 8-bit-sourced FP16
// operands (kWidth 8). k-step 4b + s (b, s < 4) holds, in lane c's slots 2c and 2c + 1, the two
// values of byte 32b + 4c + s, and in slots 2c + 8 and 2c + 9 those of byte 32b + 16 + 4c + s. So
// lane c needs words c, c + 4, c + 8 and c + 12 of a row, and byte s of each feeds k-step s.
// A warp scores a page per iteration, or a quarter page for a short single request.
constexpr int kScoreWarps = 4;
constexpr int kScoreStep = kScoreWarps * kPage;
constexpr int kScoreGroups = 16;    // groups sharing a CTA budget
constexpr int kScoreBudget = 1024;  // enough CTAs for multiple waves on Hopper
constexpr int kSingleBlocks = 640;  // roughly one wave at five CTAs per H100 SM
constexpr int kStreamingBlocks = 512;
constexpr int kStreamingScores = (24 << 20) / sizeof(float);
constexpr int kScoreStepBytes = kScoreStep * sizeof(float);
constexpr int kMinStreamingSteps = (4 << 20) / kScoreStepBytes;
constexpr int kCheckReuseSteps = (12 << 20) / kScoreStepBytes;
constexpr int kMaxStreamingSteps = (40 << 20) / kScoreStepBytes;
constexpr int kReuseProbePage = 256;
constexpr int kTwoStepGroups = 64;
constexpr int kFourStepGroups = 256;

struct ScoreParams {
  int32_t groups, min_steps;
  const uint8_t* query;
  const uint8_t* query_scales;
  const uint8_t* keys;
  const uint8_t* key_scales;
  int64_t key_page_stride, key_row_stride, scale_page_stride;
  const int32_t* block_table;
  int64_t block_table_stride;
  const int32_t* lengths;
  const int32_t* requests;
  float* scores;
  int64_t scores_stride;
  int32_t max_context;
  int32_t rows;
};

// A row's operand pairs for lane c: low[4b + s] and high[4b + s] (slots 2c and 2c + 8 of k-step
// 4b + s) from its words c + 8b and c + 8b + 4, with scale bytes 2b + c / 2 and 2b + 2 + c / 2.
__device__ __forceinline__ void decode_operand(const uint32_t (&words)[4], uint2 scales, int c,
                                               uint32_t (&low)[8], uint32_t (&high)[8]) {
  // Lane c uses even or odd scale bytes. Convert two scales per instruction and broadcast
  // each FP16 half to the four packed pairs that share it.
  const uint32_t bytes = __byte_perm(scales.x, scales.y, 0x6420 + (c / 2) * 0x1111);
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const uint16_t two = bytes >> (16 * b);
    uint32_t fp;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(fp) : "h"(two));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(fp) : "r"(0x54005400u));  // times 2**6
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t scale = __byte_perm(fp, fp, i ? 0x3232 : 0x1010);
      const uint4 pairs = decode8(words[2 * b + i], scale, scale);
      uint32_t(&out)[8] = i ? high : low;
      out[4 * b] = pairs.x;
      out[4 * b + 1] = pairs.y;
      out[4 * b + 2] = pairs.z;
      out[4 * b + 3] = pairs.w;
    }
  }
}

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int KeysPerWarp, bool Streaming = false>
__device__ __forceinline__ void score_pages(const ScoreParams& p, int group, int length,
                                            const int32_t* pages, int first, int last, int stride,
                                            int offset);

template <bool Adaptive>
__global__ void __launch_bounds__(32 * kScoreWarps) score_kernel(const ScoreParams p) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  // The score width is a graph capacity. Share CTAs according to device lengths so one
  // long request can use the whole grid of its panel even if its neighbors are empty.
  const int base = kScoreGroups * blockIdx.x;
  const bool valid = lane < kScoreGroups && base + lane < p.groups;
  const int n = valid ? min(p.lengths[base + lane], p.max_context) : 0;
  const int request_id = n > 0 ? p.requests[base + lane] : 0;
  const int steps = n > 0 ? 1 + (n - 1) / kScoreStep : 0;
  const int total = __reduce_add_sync(0xffffffff, steps);
  if (blockIdx.y >= total) return;

  // The sum of unrounded block counts is at most kScoreBudget. Rounding each group's
  // count up needs at most one extra CTA per group. Each warp computes the same prefix sums.
  const unsigned chunk = max(p.min_steps, (total + kScoreBudget - 1) / kScoreBudget);
  const int count = (steps + chunk - 1) / chunk;
  int end = count;
#pragma unroll
  for (int i = 1; i < kScoreGroups; i *= 2) {
    const int other = __shfl_up_sync(0xffffffff, end, i);
    if (lane >= i) end += other;
  }
  const unsigned mask = __ballot_sync(0xffffffff, lane < kScoreGroups && end > blockIdx.y);
  if (!mask) return;
  const int owner = __ffs(mask) - 1;
  const int group = base + owner;
  const int length = __shfl_sync(0xffffffff, n, owner);
  const int run = kScoreWarps * chunk;
  const int first_page = (blockIdx.y - __shfl_sync(0xffffffff, end - count, owner)) * run;
  const int64_t request = __shfl_sync(0xffffffff, request_id, owner);
  const int32_t* pages = p.block_table + request * p.block_table_stride;
  const int last_page = min(first_page + run, 1 + (length - 1) / kPage);
  // Streaming keys leaves more L2 for the following Top-K. For a single
  // panel, total covers every live group, rounded up to whole score steps.
  // Avoid streaming when the working set is tiny or scores alone fill L2.
  const int score_steps = total * p.rows;
  bool stream = Adaptive && score_steps >= kMinStreamingSteps && score_steps <= kMaxStreamingSteps;
  if (stream && score_steps >= kCheckReuseSteps) {
    // A shared first page alone need not imply substantial key reuse.
    // Probe 16K tokens into each request, clamped to its last live page.
    int page_id = -1;
    if (n > 0) {
      const int probe = min(kReuseProbePage, (n - 1) / kPage);
      page_id = p.block_table[static_cast<int64_t>(request_id) * p.block_table_stride + probe];
    }
    const int owner_page = __shfl_sync(0xffffffff, page_id, owner);
    stream = __popc(__ballot_sync(0xffffffff, n > 0 && page_id == owner_page)) == 1;
  }
  if (stream) {
    score_pages<kPage, true>(p, group, length, pages, first_page + warp, last_page, kScoreWarps, 0);
  } else {
    score_pages<kPage>(p, group, length, pages, first_page + warp, last_page, kScoreWarps, 0);
  }
}

// A tensor-parallel rank often has just one request. With a single block-table row
// there is no mapping to look up. Choose the warp tile from the live length on replay.
template <bool Streaming>
__global__ void __launch_bounds__(32 * kScoreWarps) score_one_kernel(const ScoreParams p) {
  constexpr int kShortKeys = 48 * 1024;
  constexpr int kQuarter = kPage / kScoreWarps;
  const int length = min(p.lengths[0], p.max_context);
  if (length <= 0) return;
  const int last = 1 + (length - 1) / kPage;
  const int warp = threadIdx.x / 32;
  if (length <= kShortKeys) {
    if (blockIdx.x >= last) return;
    score_pages<kQuarter>(p, 0, length, p.block_table, blockIdx.x, last, gridDim.x,
                          warp * kQuarter);
  } else {
    const int first = blockIdx.x * kScoreWarps;
    if (first >= last) return;
    score_pages<kPage, Streaming>(p, 0, length, p.block_table, first + warp, last,
                                  gridDim.x * kScoreWarps, 0);
  }
}

template <int KeysPerWarp, bool Streaming>
__device__ __forceinline__ void score_pages(const ScoreParams& p, int group, int length,
                                            const int32_t* pages, int first, int last, int stride,
                                            int offset) {
  static_assert(KeysPerWarp % 16 == 0);
  const int lane = threadIdx.x % 32, g = lane / 4, c = lane % 4;
  uint32_t q_low[8] = {}, q_high[8] = {};  // query row g
  if (g < p.rows) {
    const int64_t row = static_cast<int64_t>(group) * p.rows + g;
    const uint32_t* v = reinterpret_cast<const uint32_t*>(p.query + row * kPacked);
    const uint32_t words[4] = {v[c], v[c + 4], v[c + 8], v[c + 12]};
    decode_operand(words, *reinterpret_cast<const uint2*>(p.query_scales + row * kScales), c, q_low,
                   q_high);
  }
  for (int page = first; page < last; page += stride) {
    const int64_t block = pages[page];
    const uint8_t* values = p.keys + block * p.key_page_stride + (offset + g) * p.key_row_stride;
    const uint8_t* scale_bytes =
        p.key_scales + block * p.scale_page_stride + (offset + g) * kScales;
    uint32_t words[KeysPerWarp / 8][4];
    uint2 scales[KeysPerWarp / 8];
#pragma unroll
    for (int r = 0; r < KeysPerWarp / 8; ++r) {
      const uint32_t* v = reinterpret_cast<const uint32_t*>(values + 8 * r * p.key_row_stride);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t* word = v + c + 4 * i;
        words[r][i] = Streaming ? __ldcs(word) : __ldg(word);
      }
      scales[r] = __ldg(reinterpret_cast<const uint2*>(scale_bytes + 8 * r * kScales));
    }
#pragma unroll
    for (int j = 0; j < KeysPerWarp / 16; ++j) {
      uint32_t low[2][8], high[2][8];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        decode_operand(words[2 * j + h], scales[2 * j + h], c, low[h], high[h]);
      }
      float d[4] = {};
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        mma_m16n8k16(d, low[0][t], low[1][t], high[0][t], high[1][t], q_low[t], q_high[t]);
      }
      // Lane (g, c) owns keys g and g + 8 of this tile for queries 2c and 2c + 1.
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (2 * c + q >= p.rows) continue;
        const int64_t row = static_cast<int64_t>(group) * p.rows + 2 * c + q;
        float* out = p.scores + row * p.scores_stride;
        const int key = page * kPage + offset + 16 * j + g;
        if (key < length) out[key] = d[q];
        if (key + 8 < length) out[key + 8] = d[q + 2];
      }
    }
  }
}

}  // namespace

namespace {

Params select_params(TensorView query, TensorView query_scales, TensorView key_cache,
                     TensorView key_scales, TensorView row_ends, TensorView tile_requests,
                     TensorView block_table, TensorView thresholds, TensorView counters,
                     TensorView candidates, int64_t key_rows, int64_t ties) {
  Params p = {};
  p.query = static_cast<const uint8_t*>(query.data_ptr());
  p.query_scales = static_cast<const uint8_t*>(query_scales.data_ptr());
  p.keys = static_cast<const uint8_t*>(key_cache.data_ptr());
  p.key_scales = static_cast<const uint8_t*>(key_scales.data_ptr());
  p.key_page_stride = key_cache.stride(0);
  p.key_row_stride = key_cache.stride(1);
  p.scale_page_stride = key_scales.stride(0);
  p.row_ends = static_cast<const int32_t*>(row_ends.data_ptr());
  p.tile_requests = static_cast<const int32_t*>(tile_requests.data_ptr());
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.block_table_stride = block_table.stride(0);
  p.thresholds = static_cast<float*>(thresholds.data_ptr());
  p.counters = static_cast<int32_t*>(counters.data_ptr());
  p.pairs = static_cast<int64_t*>(candidates.data_ptr());
  p.slots_per_row = candidates.size(1);
  p.key_rows = static_cast<int32_t>(key_rows);
  p.ties = static_cast<int32_t>(ties);
  p.tiles = static_cast<int32_t>(tile_requests.size(0));
  return p;
}

// Set the dynamic shared memory attribute once per device for each kernel.
template <auto Kernel, int SharedBytes>
bool reserve_shared(int device) {
  static std::atomic<uint64_t> configured{0};
  const uint64_t bit = device >= 0 && device < 64 ? uint64_t{1} << device : 0;
  if (!(configured.load(std::memory_order_acquire) & bit)) {
    if (cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes) !=
        cudaSuccess) {
      return false;
    }
    configured.fetch_or(bit, std::memory_order_release);
  }
  return true;
}

}  // namespace

// Check state capacity and stream residency before the sweep writes repair state.
bool sdsa_can_repair_nvfp4(TensorView query, TensorView candidates, int64_t ctas) {
  // The Python selector requires query.size(0) == kRows * tile_requests.size(0).
  if (query.size(0) / kRows > kMaxTiles || candidates.size(1) < kStateInts / 2) return false;
  const int device = query.device().device_id;
  ffi::CUDADeviceGuard device_guard(device);
  int cooperative = 0;
  TVM_FFI_ICHECK_EQ(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device),
                    cudaSuccess);
  if (!cooperative) return false;
  if (!reserve_shared<repair_kernel, kRepairSharedBytes>(device)) {
    cudaGetLastError();
    return false;
  }

  // A one-block cluster lets the occupancy API account for stream SM partitions.
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {1, 1, 1};
  cudaLaunchConfig_t config{dim3(static_cast<unsigned>(ctas)), dim3(kThreads), kRepairSharedBytes,
                            get_stream(query.device()),        &attr,          1};
  int resident = 0;
  TVM_FFI_ICHECK_EQ(cudaOccupancyMaxActiveClusters(&resident, repair_kernel, &config), cudaSuccess);
  return ctas <= resident;
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(can_repair_nvfp4, sdsa_can_repair_nvfp4);

// Sweep 0 of indexer_threshold_select for NVFP4 on sm_90a (see indexer._select_sm90).
void sdsa_select_nvfp4(TensorView query, TensorView query_scales, TensorView key_cache,
                       TensorView key_scales, TensorView row_ends, TensorView tile_requests,
                       TensorView block_table, TensorView thresholds, TensorView counters,
                       TensorView candidates, tvm::ffi::Optional<TensorView> arrivals,
                       tvm::ffi::Optional<TensorView> ranges, int64_t key_rows, int64_t ties,
                       int64_t dense, int64_t workers) {
  ffi::CUDADeviceGuard device_guard(query.device().device_id);
  Params p = select_params(query, query_scales, key_cache, key_scales, row_ends, tile_requests,
                           block_table, thresholds, counters, candidates, key_rows, ties);
  p.workers = static_cast<int32_t>(workers);
  p.dense = static_cast<int32_t>(dense);
  if (ranges.has_value()) {  // the CUDA repair follows: classify the rows, flag the tiles
    p.arrivals = static_cast<int32_t*>(arrivals.value().data_ptr());
    p.ranges = static_cast<int32_t*>(ranges.value().data_ptr());
    p.rows = static_cast<int32_t>(ranges.value().size(1));
    TVM_FFI_ICHECK_GE(2 * p.slots_per_row, kStateInts) << "Too few slots for the SM90 repair";
  }
  const int64_t steps = (key_rows + kKeys - 1) / kKeys;
  TVM_FFI_ICHECK_LE((steps + workers - 1) / workers, kMaxRun) << "Too few select workers";
  TVM_FFI_ICHECK((reserve_shared<select_kernel, kSelectSharedBytes>(query.device().device_id)))
      << "Cannot reserve shared memory for the SM90 select";
  select_kernel<<<dim3(p.tiles, static_cast<unsigned>(workers)), kThreads, kSelectSharedBytes,
                  get_stream(query.device())>>>(p);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "SM90 select launch failed";
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(select_nvfp4, sdsa_select_nvfp4);

// The repair after sweep 0 (run with arrivals and ranges) for NVFP4 on sm_90a (see
// indexer._select_sm90): a cooperative launch of `ctas` CTAs, at most one per SM.
void sdsa_repair_nvfp4(TensorView query, TensorView query_scales, TensorView key_cache,
                       TensorView key_scales, TensorView row_ends, TensorView tile_requests,
                       TensorView block_table, TensorView thresholds, TensorView counters,
                       TensorView candidates, TensorView arrivals, TensorView ranges,
                       int64_t key_rows, int64_t ties, int64_t ctas) {
  ffi::CUDADeviceGuard device_guard(query.device().device_id);
  Params p = select_params(query, query_scales, key_cache, key_scales, row_ends, tile_requests,
                           block_table, thresholds, counters, candidates, key_rows, ties);
  p.arrivals = static_cast<int32_t*>(arrivals.data_ptr());
  p.ranges = static_cast<int32_t*>(ranges.data_ptr());
  p.rows = static_cast<int32_t>(ranges.size(1));
  TVM_FFI_ICHECK_LE(p.tiles, kMaxTiles) << "Too many query tiles for the SM90 repair";
  TVM_FFI_ICHECK_GE(2 * p.slots_per_row, kStateInts) << "Too few slots for the SM90 repair";
  void* args[] = {&p};
  TVM_FFI_ICHECK_EQ(
      cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(repair_kernel),
                                  dim3(static_cast<unsigned>(ctas)), dim3(kThreads), args,
                                  kRepairSharedBytes, get_stream(query.device())),
      cudaSuccess)
      << "SM90 repair launch failed";
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(repair_nvfp4, sdsa_repair_nvfp4);

// indexer_scores for NVFP4 on sm_90a (see indexer.indexer_scores).
void sdsa_score_nvfp4(TensorView query, TensorView query_scales, TensorView key_cache,
                      TensorView key_scales, TensorView block_table, TensorView lengths,
                      TensorView requests, TensorView scores) {
  ffi::CUDADeviceGuard device_guard(query.device().device_id);
  ScoreParams p{};
  p.query = static_cast<const uint8_t*>(query.data_ptr());
  p.query_scales = static_cast<const uint8_t*>(query_scales.data_ptr());
  p.keys = static_cast<const uint8_t*>(key_cache.data_ptr());
  p.key_scales = static_cast<const uint8_t*>(key_scales.data_ptr());
  p.key_page_stride = key_cache.stride(0);
  p.key_row_stride = key_cache.stride(1);
  p.scale_page_stride = key_scales.stride(0);
  p.block_table = static_cast<const int32_t*>(block_table.data_ptr());
  p.block_table_stride = block_table.stride(0);
  p.lengths = static_cast<const int32_t*>(lengths.data_ptr());
  p.requests = static_cast<const int32_t*>(requests.data_ptr());
  p.scores = static_cast<float*>(scores.data_ptr());
  p.scores_stride = scores.stride(0);
  p.max_context = static_cast<int32_t>(std::min<int64_t>(scores.size(1), INT32_MAX));
  p.groups = static_cast<int32_t>(requests.size(0));
  p.rows = static_cast<int32_t>(scores.size(0) / p.groups);
  if (p.groups == 1 && block_table.size(0) == 1) {
    const int64_t pages = (scores.size(1) + kPage - 1) / kPage;
    // Streaming key loads favor reuse of the scores by Top-K. Keep ordinary
    // loads for score buffers that can occupy half the H100 L2 or more.
    if (scores.size(1) * p.rows < kStreamingScores) {
      const auto blocks = std::min<int64_t>(pages, kStreamingBlocks);
      score_one_kernel<true><<<blocks, 32 * kScoreWarps, 0, get_stream(query.device())>>>(p);
    } else {
      const auto blocks = std::min<int64_t>(pages, kSingleBlocks);
      score_one_kernel<false><<<blocks, 32 * kScoreWarps, 0, get_stream(query.device())>>>(p);
    }
    TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "SM90 single scorer launch failed";
    return;
  }
  const int panels = (p.groups + kScoreGroups - 1) / kScoreGroups;
  // Many groups (notably prefill samples) provide enough parallelism to amortize
  // each query load across more pages. The host bound must round up per group.
  p.min_steps = p.groups >= kFourStepGroups ? 4 : (p.groups >= kTwoStepGroups ? 2 : 1);
  const int keys = kScoreStep * p.min_steps;
  const int64_t runs = (scores.size(1) + keys - 1) / keys;
  const int64_t ctas =
      std::min<int64_t>(runs * std::min(p.groups, kScoreGroups), kScoreBudget + kScoreGroups);
  const dim3 grid(panels, static_cast<unsigned>(ctas));
  // Preserve the original kernel for multi-panel runs (including prefill
  // samples) and graphs whose capacity cannot reach the streaming window.
  if (panels == 1 && runs * p.groups * p.rows >= kMinStreamingSteps) {
    score_kernel<true><<<grid, 32 * kScoreWarps, 0, get_stream(query.device())>>>(p);
  } else {
    score_kernel<false><<<grid, 32 * kScoreWarps, 0, get_stream(query.device())>>>(p);
  }
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "SM90 scorer launch failed";
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(score_nvfp4, sdsa_score_nvfp4);
