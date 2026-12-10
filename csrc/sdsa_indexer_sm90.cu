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
#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>

#include "tvm_ffi_utils.h"

namespace {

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
constexpr int kSharedBytes = (1 + kStages) * kOperandBytes + kStagedBytes + kRawRingBytes +
                             kPageTableBytes + 2 * kStages * 8 + 16 + 1024;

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
  const float* thresholds;
  int32_t* counters;
  int64_t* pairs;
  int64_t slots_per_row;
  int32_t key_rows, workers, ties, dense;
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

__global__ void __launch_bounds__(kThreads, 1) select_kernel(const Params p) {
  extern __shared__ uint8_t raw_shared[];
  uint8_t* shared = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw_shared) + 1023) &
                                               ~uintptr_t{1023});
  uint8_t* query = shared;
  uint8_t* stages = shared + kOperandBytes;
  uint8_t* staged_all = stages + kStages * kOperandBytes;
  uint8_t* raw = stages + kStages * kOperandBytes + kStagedBytes;
  int32_t* page_table = reinterpret_cast<int32_t*>(raw + kRawRingBytes);
  uint64_t* full = reinterpret_cast<uint64_t*>(page_table + 2 * kMaxRun);
  uint64_t* empty = full + kStages;
  int* job_end_shared = reinterpret_cast<int*>(empty + kStages);

  const int thread = threadIdx.x;
  const int job = blockIdx.x, worker = blockIdx.y;
  const int64_t first_row = static_cast<int64_t>(job) * kRows;
  if (thread == 0) {
    *job_end_shared = 0;
    for (int s = 0; s < kStages; ++s) {
      bar_init(full + s, 128);
      bar_init(empty + s, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (thread < kRows) {
    atomicMax(job_end_shared, row_end(p, first_row + thread));
  }
  __syncthreads();
  // A tile of only rows of at most `dense` keys exits here.
  const int job_end = *job_end_shared;
  const int job_steps = (job_end + kKeys - 1) / kKeys;
  const int run = (job_steps + p.workers - 1) / p.workers;
  const int first = worker * run;
  const int count = min(run, job_steps - first);
  if (count <= 0) return;

  // The query tile, decoded once by all threads.
  const int64_t request = p.tile_requests[job];
  const int32_t* pages = p.block_table + request * p.block_table_stride;
  // The run's page indices; pages at or past the tile's keys read page 0.
  for (int j = thread; j < 2 * count; j += kThreads) {
    const int page = 2 * first + j;
    page_table[j] = page * kPage < job_end ? pages[page] : 0;
  }
  if (thread < 2 * kRows) {
    const int r = thread % kRows, h = thread / kRows;
    const Half half = load_half(p.query + (first_row + r) * kPacked,
                                p.query_scales + (first_row + r) * kScales, h);
    store_half(query, r, h, half);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();

  if (thread >= 512) {
    // Producer: thread n copies key n of each step (both halves) kAhead - 1 steps ahead and
    // decodes it into the step's stage.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    const int n = thread - 512;
    // Raw bytes go by cp.async, kAhead - 1 steps ahead, to a ring of kAhead slots of kRawChunks
    // planes; plane c < 4 holds the 128 threads' 16-byte chunks c side by side, and plane 4 their
    // 8 scale bytes (no bank conflicts).
    const uint32_t ring = smem_addr(raw) + 16 * n;
    const uint8_t* values = p.keys + (n % kPage) * p.key_row_stride;
    const uint8_t* scales = p.key_scales + (n % kPage) * kScales;
    auto fetch = [&](int i) {
      if (i < count) {
        const int64_t block = page_table[2 * i + n / kPage];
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
      const uint8_t* slot = raw + (i % kAhead) * kRawChunks * 2048 + 16 * n;
      const uint2 scales = *reinterpret_cast<const uint2*>(slot - 8 * n + 2048 * 4);
      Half halves[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        halves[h].packed[0] = *reinterpret_cast<const uint4*>(slot + 2048 * (2 * h));
        halves[h].packed[1] = *reinterpret_cast<const uint4*>(slot + 2048 * (2 * h + 1));
        halves[h].scales = h == 0 ? scales.x : scales.y;
      }
      const int stage = i % kStages;
      if (i >= kStages) bar_wait(empty + stage, ((i / kStages) & 1) ^ 1);
      store_half(stages + stage * kOperandBytes, n, 0, halves[0]);
      store_half(stages + stage * kOperandBytes, n, 1, halves[1]);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      bar_arrive(full + stage);
    }
    return;
  }

  // Consumers: warpgroup g scores rows 64 (g % 2) to 64 (g % 2) + 63 against the steps of parity
  // g / 2 (so one atomic add per row reserves 128 keys' slots); a thread holds rows r and r + 8.
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;");
  const int group = thread / 128, warp = (thread / 32) % 4, lane = thread % 32;
  const int quad = lane % 4;
  int64_t row[2];
  float threshold[2];
  int end[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    row[h] = first_row + 64 * (group % 2) + 16 * warp + lane / 4 + 8 * h;
    threshold[h] = p.thresholds[row[h]];
    end[h] = row_end(p, row[h]);
  }
  const uint32_t query_low = descriptor_low(smem_addr(query) + (group % 2) * 64 * 128);
  const uint32_t keys_low = descriptor_low(smem_addr(stages));
  const uint32_t staged = smem_addr(staged_all) + thread * kStagedStride;
  float acc[64] = {};  // fence_operands reads it before the first wgmma
  for (int i = group / 2; i < count; i += 2) {
    const int stage = i % kStages;
    bar_wait(full + stage, (i / kStages) & 1);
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
    bar_arrive(empty + stage);
    select_step(acc, (first + i) * kKeys, quad, threshold, end, row, staged, p);
  }
}

// The decode scorer: scores of groups of 1 to 8 query rows against their request's paged keys,
// with the Triton scorer's MMAs, so its scores bit for bit: mma.sync m16n8k16 with the group's rows
// (padded to 16 with zeros) as A and 8 keys as B, in Triton's K order for 8-bit-sourced FP16
// operands (kWidth 8). k-step 4b + s (b, s < 4) holds, in lane c's slots 2c and 2c + 1, the two
// values of byte 32b + 4c + s, and in slots 2c + 8 and 2c + 9 those of byte 32b + 16 + 4c + s. So
// lane c needs words c, c + 4, c + 8 and c + 12 of a row, and byte s of each feeds k-step s.
// A warp scores a 64-key page per iteration.
constexpr int kScoreWarps = 4;
constexpr int kScorePages = 8;  // pages per CTA

struct ScoreParams {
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
  int32_t rows;
};

// A row's operand pairs for lane c: low[4b + s] and high[4b + s] (slots 2c and 2c + 8 of k-step
// 4b + s) from its words c + 8b and c + 8b + 4, with scale bytes 2b + c / 2 and 2b + 2 + c / 2.
__device__ __forceinline__ void decode_operand(const uint32_t (&words)[4], uint2 scales, int c,
                                               uint32_t (&low)[8], uint32_t (&high)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {  // word c + 4i: b = i / 2, slots low (i even) or high (i odd)
    const uint32_t word = i < 2 ? scales.x : scales.y;
    const uint32_t scale = scale_pair((word >> (8 * (2 * (i & 1) + c / 2))) & 0xFF);
    const uint4 pairs = decode8(words[i], scale, scale);
    uint32_t(&out)[8] = (i & 1) ? high : low;
    const int t = 4 * (i / 2);
    out[t] = pairs.x;
    out[t + 1] = pairs.y;
    out[t + 2] = pairs.z;
    out[t + 3] = pairs.w;
  }
}

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0,
                                             uint32_t b1) {
  // Rows 8 to 15 of A (a1, a3) are the zero padding.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, "
      "{%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(32 * kScoreWarps) score_kernel(const ScoreParams p) {
  const int group = blockIdx.x;
  const int length = p.lengths[group];
  const int first_page = blockIdx.y * kScorePages;
  if (first_page * kPage >= length) return;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, c = lane % 4;
  const int64_t request = p.requests[group];
  const int32_t* pages = p.block_table + request * p.block_table_stride;

  uint32_t a0[8] = {}, a2[8] = {};  // query row g
  if (g < p.rows) {
    const int64_t row = static_cast<int64_t>(group) * p.rows + g;
    const uint32_t* v = reinterpret_cast<const uint32_t*>(p.query + row * kPacked);
    const uint32_t words[4] = {v[c], v[c + 4], v[c + 8], v[c + 12]};
    decode_operand(words, *reinterpret_cast<const uint2*>(p.query_scales + row * kScales), c, a0,
                   a2);
  }
  const int last_page = min(first_page + kScorePages, (length + kPage - 1) / kPage);
  for (int page = first_page + warp; page < last_page; page += kScoreWarps) {
    const int64_t block = pages[page];
    const uint8_t* values = p.keys + block * p.key_page_stride + g * p.key_row_stride;
    const uint8_t* scale_bytes = p.key_scales + block * p.scale_page_stride + g * kScales;
    uint32_t words[8][4];  // rows 8r + g: words c, c + 4, c + 8, c + 12
    uint2 scales[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const uint32_t* v = reinterpret_cast<const uint32_t*>(values + 8 * r * p.key_row_stride);
#pragma unroll
      for (int i = 0; i < 4; ++i) words[r][i] = __ldg(v + c + 4 * i);
      scales[r] = __ldg(reinterpret_cast<const uint2*>(scale_bytes + 8 * r * kScales));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // keys 16j to 16j + 15 of the page
      float d[2][4] = {};
#pragma unroll
      for (int h = 0; h < 2;
           ++h) {  // keys 16j + 8h to 16j + 8h + 7: B column g is row 16j + 8h + g
        uint32_t b0[8], b1[8];
        decode_operand(words[2 * j + h], scales[2 * j + h], c, b0, b1);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_m16n8k16(d[h], a0[t], a2[t], b0[t], b1[t]);
      }
      // d[h][0], d[h][1]: query row g, keys 16j + 8h + 2c and + 1.
      if (g < p.rows) {
        float* out = p.scores + (static_cast<int64_t>(group) * p.rows + g) * p.scores_stride;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int key = page * kPage + 16 * j + 8 * h + 2 * c;
          if (key < length) out[key] = d[h][0];
          if (key + 1 < length) out[key + 1] = d[h][1];
        }
      }
    }
  }
}

}  // namespace

// Sweep 0 of indexer_threshold_select for NVFP4 on sm_90a (see indexer._select_sm90).
void sdsa_select_nvfp4(TensorView query, TensorView query_scales, TensorView key_cache,
                       TensorView key_scales, TensorView row_ends, TensorView tile_requests,
                       TensorView block_table, TensorView thresholds, TensorView counters,
                       TensorView candidates, int64_t key_rows, int64_t ties, int64_t dense,
                       int64_t workers) {
  ffi::CUDADeviceGuard device_guard(query.device().device_id);
  Params p;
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
  p.thresholds = static_cast<const float*>(thresholds.data_ptr());
  p.counters = static_cast<int32_t*>(counters.data_ptr());
  p.pairs = static_cast<int64_t*>(candidates.data_ptr());
  p.slots_per_row = candidates.size(1);
  p.key_rows = static_cast<int32_t>(key_rows);
  p.workers = static_cast<int32_t>(workers);
  p.ties = static_cast<int32_t>(ties);
  p.dense = static_cast<int32_t>(dense);
  const int tiles = static_cast<int>(tile_requests.size(0));
  const int64_t steps = (key_rows + kKeys - 1) / kKeys;
  TVM_FFI_ICHECK_LE((steps + workers - 1) / workers, kMaxRun) << "Too few select workers";
  // The attribute is per device (context): set it once on each, marked only after it succeeds.
  static std::atomic<uint64_t> configured{0};
  const int device = query.device().device_id;
  const uint64_t bit = device >= 0 && device < 64 ? uint64_t{1} << device : 0;
  if (!(configured.load(std::memory_order_acquire) & bit)) {
    TVM_FFI_ICHECK_EQ(cudaFuncSetAttribute(
                          select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes),
                      cudaSuccess)
        << "Cannot reserve shared memory for the SM90 select";
    configured.fetch_or(bit, std::memory_order_release);
  }
  select_kernel<<<dim3(tiles, static_cast<unsigned>(workers)), kThreads, kSharedBytes,
                  get_stream(query.device())>>>(p);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "SM90 select launch failed";
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(select_nvfp4, sdsa_select_nvfp4);

// indexer_scores for NVFP4 on sm_90a (see indexer.indexer_scores).
void sdsa_score_nvfp4(TensorView query, TensorView query_scales, TensorView key_cache,
                      TensorView key_scales, TensorView block_table, TensorView lengths,
                      TensorView requests, TensorView scores) {
  ffi::CUDADeviceGuard device_guard(query.device().device_id);
  ScoreParams p;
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
  const int groups = static_cast<int>(requests.size(0));
  p.rows = static_cast<int32_t>(scores.size(0) / groups);
  const int64_t ctas = (scores.size(1) + kScorePages * kPage - 1) / (kScorePages * kPage);
  score_kernel<<<dim3(groups, static_cast<unsigned>(ctas)), 32 * kScoreWarps, 0,
                 get_stream(query.device())>>>(p);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess) << "SM90 scorer launch failed";
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(score_nvfp4, sdsa_score_nvfp4);
