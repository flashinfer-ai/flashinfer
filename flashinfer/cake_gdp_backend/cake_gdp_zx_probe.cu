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

// The probe of a routed Cake GDP prefill call (ZX ROUTE in the registry): one cluster of one CTA
// per window reads the gates of the call's long sequence (tokens ``rs .. re``, from the plan's host
// offsets) over ``windows`` windows of ``window`` tokens spread evenly from its first token to its
// last, for every head. A sufficiently long run of slow windows on one head selects ZX (1).
// Most classes require all windows. Long H40 splits can lose parallelism over just part
// of the sequence, so they also switch on a sustained slow prefix or suffix. Such a head sets
// the plan's time (its rows run without saturated cuts), and the ZX program's time does not depend
// on the gates. Each token's term is ``min(0, rn(log2(g + 1e-10) 65536))`` and a (window, head) sum
// is an integer, so the decision depends on the gates alone (any order, any launch). CTA 0 then
// writes the call's route words: the C program's item table, copied from the plan's (on a slow call
// with every CTA's item list empty: the C program runs no item and writes nothing), and the mode
// word after the ZX program's tensormap slots, which the ZX program reads (on a fast call it
// returns at once). On a slow call it also zeroes the ZX program's flag words, which that launch
// leaves zero again. On SM100 and SM103, an intermediate decay can favor three evenly spaced splits
// per head. These use the C program with fewer active CTAs and the same plan guard.
//
// CTA k sums window k: thread t reads head t % H at tokens r, r + R, ... of the window (r = t / H,
// R = kThreads / H token groups), so a warp reads consecutive words, and each CTA loads its gates
// (CTA 0 also the item table) in one round trip. Each CTA stores its window's mask of the heads
// that reach the threshold into CTA 0's shared memory (distributed shared memory, a slot per
// window: no zeroing; after a first cluster barrier, which every CTA passes once all have started),
// arrives on a second one and exits; CTA 0 waits on it and checks the masks in token order.
//
// The C program is the probe's programmatic dependent (PDL): it waits for the probe's completion
// (griddepcontrol.wait) before its first read of a route word. On a sequence of at most
// kEarlyTokens tokens every CTA lets it launch at its start, so the short call's C program launches
// and runs its prologue beside the probe; on a longer one CTA 0 lets it launch once the mode is
// decided (the other CTAs exit before), so the C program's prologue runs beside the probe's stores
// (an early launch of a long call's C program made the call slower).

#include <cuda_runtime.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#include <cstdint>

namespace cake_gdp_zx_probe {

constexpr int kThreads = 512;
constexpr int kMaxWindows = 8;  // one CTA per window in one cluster (the portable cluster size)
constexpr int kMaxHeads = 128;
constexpr int kSlots = 8;           // gate words per thread loaded in the first round trip
constexpr int kCopy = 4;            // item table words per thread of CTA 0 loaded with the gates
constexpr int kEarlyTokens = 2048;  // the longest sequence whose C program launches at the start

struct Args {
  const float* gate;    // [T, H]
  const int32_t* ctab;  // the plan's item table of the C program
  int32_t* out;         // the C program's item table (words 0 .. ctab_words): the probe's copy
  int32_t* flags;       // the ZX program's flag words
  int32_t flag_words;
  int32_t ctab_words;
  int32_t csr_at;  // the item table's CTA list offsets: words csr_at .. csr_at + csr_words
  int32_t csr_words;
  int32_t heads;
  int32_t win;                 // tokens of one probe window (at most the sequence's)
  int32_t bound;               // a (window, head) pair is fast iff its fixed-point sum <= bound
  int32_t early;               // 1: the C program may launch at the probe's start
  int32_t slow_run;            // consecutive slow windows on any one head that justify ZX
  int32_t span;                // chunks per row in the three-way split, or zero to keep the plan
  int32_t mid_bound;           // fast bound for keeping the original cuts
  int32_t* mode;               // the mode word (after the ZX program's tensormap slots)
  int32_t start[kMaxWindows];  // each window's first token (the host's)
};

__device__ __forceinline__ int term(float g) {
  const int v = __float2int_rn(log2f(g + 1e-10f) * 65536.0f);
  return v < 0 ? v : 0;
}

template <bool Isolate>
__global__ void __launch_bounds__(kThreads) zx_probe_kernel(Args a) {
  __shared__ int sums[kMaxHeads];
  __shared__ uint32_t masks[kMaxWindows][kMaxHeads / 32];  // CTA 0's: each window's fast heads
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int t = threadIdx.x;
  const int H = a.heads;
#if __CUDA_ARCH__ == 1000
  const bool three_way = a.span != 0 && a.csr_words == 149;
#elif __CUDA_ARCH__ == 1030
  const bool three_way = a.span != 0 && a.csr_words == 153;
#else
  constexpr bool three_way = false;
#endif
  const int R = kThreads / H;
  const int head = t % H;
  const int r = t / H;
  if (t < H) sums[t] = 0;
  // a short call's C program (this launch's programmatic dependent) may launch now: it reads no
  // route word before its grid dependency wait, which returns after this launch completes
  if (a.early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // every CTA of the cluster runs before any store into CTA 0's shared memory (arrive now, wait
  // before the store)
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // one round trip: CTA 0's first kCopy table words per thread and this thread's first kSlots
  // tokens of the window (1 = no term)
  int32_t w[kCopy];
  if (rank == 0) {
#pragma unroll
    for (int k = 0; k < kCopy; ++k) {
      const int i = k * kThreads + t;
      w[k] = i < a.ctab_words ? __ldg(a.ctab + i) : 0;
    }
  }
  int start = 0;  // the window's first token (a select over the parameter words, no local copy)
#pragma unroll
  for (int m = 0; m < kMaxWindows; ++m) start = m == static_cast<int>(rank) ? a.start[m] : start;
#if __CUDA_ARCH__ == 1070
  // With five CTAs per head, a slow prefix reaching the first cut can
  // serialize the first two pieces. Test the end of that prefix directly.
  const int length = a.start[7] - a.start[0] + a.win;
  const bool prefix = a.slow_run == 3 && gridDim.x == 8 && a.csr_words == 201 && length >= 14337 &&
                      length <= 32768 && a.win == 64;
  if (prefix && rank == 1) start = a.start[0] + length / 5 - a.win;
#endif
  const bool live = r < R;
  const float* p = a.gate + (static_cast<int64_t>(start) + r) * H + head;
  const int64_t step = static_cast<int64_t>(R) * H;
  float g[kSlots];
#pragma unroll
  for (int j = 0; j < kSlots; ++j) g[j] = live && r + j * R < a.win ? __ldg(p + j * step) : 1.0f;
  int part = 0;
#pragma unroll
  for (int j = 0; j < kSlots; ++j) part += term(g[j]);
  if (live) {
    for (int j = kSlots; r + j * R < a.win; ++j) part += term(__ldg(p + j * step));
  }
  __syncthreads();  // the sums zeroed
  if (part != 0) atomicAdd(&sums[head], part);
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (t < kMaxHeads) {
    // In the H40 three-way case the two unused mask words hold the second threshold.
    const bool mid_lane = (three_way || Isolate) && t >= 64;
    const int h = mid_lane ? t - 64 : t;
    const uint32_t m =
        __ballot_sync(0xffffffffu, h < H && sums[h] <= (mid_lane ? a.mid_bound : a.bound));
    if ((t & 31) == 0) {
      const uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(&masks[rank][t >> 5]));
      uint32_t remote;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(remote) : "r"(local));
      asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(remote), "r"(m) : "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  if (rank != 0) return;
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  int slow_head = 0, mid_head = 0;
  if (t < H) {
    int run = 0, mid_run = 0;
    for (int k = 0; k < static_cast<int>(gridDim.x); ++k) {
      const bool fast = (masks[k][t >> 5] >> (t & 31)) & 1u;
      run = fast ? 0 : run + 1;
      slow_head |= run >= a.slow_run;
#if __CUDA_ARCH__ == 1070
      slow_head |= prefix && k == 1 && run == 2;
#endif
      if (Isolate) {
        // Only isolate a slow head if every other head is fast in every sample.
        mid_head |= ((masks[k][2 + (t >> 5)] >> (t & 31)) & 1u) == 0;
      } else if (three_way) {
        const bool quick = (masks[k][2 + (t >> 5)] >> (t & 31)) & 1u;
        mid_run = quick ? 0 : mid_run + 1;
        // A slow prefix delays every later cut. Ignore isolated pairs elsewhere.
        mid_head |= mid_run >= 3 || (k == 1 && mid_run == 2);
      }
    }
  }
  const int slow = __syncthreads_or(slow_head);
  // a longer call's C program may launch now
  if (!a.early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // the item table, on a slow call with every CTA's item list empty
  const int c0 = a.csr_at;
  const int c1 = a.csr_at + a.csr_words;
  if constexpr (Isolate) {
    if (slow && __syncthreads_count(mid_head) == 1) {
      // The second threshold includes every slow head, so the writer is unique.
      if (slow_head) sums[0] = t;
      __syncthreads();
      const int h = sums[0];
      // The checkpoint table has a sequence count, two offsets and a base after its CSR.
      // Two more words describe the single-head seed and suffix tables that follow.
      const int parts = a.ctab[c1 + 4];
      const int seed = c1 + 6;
      const int suffix = seed + a.ctab[c1 + 5];
      const int end = 2 * ((3 * (a.start[7] + a.win) + 127) / 128);
      for (int i = t; i < a.ctab_words; i += kThreads) {
        int v = a.ctab[i];
        // An inactive split row has a positive cut at the padded end and a negative
        // span. Disable all the head's rows, including its first one, without
        // disturbing the CSR offsets or the stale-plan guard.
        if (i < c0 && (i & 3) >= 2 && a.ctab[(i & ~3) + 1] == h) v = (i & 3) == 2 ? end : -6;
        const int row_word = i >= suffix ? i - suffix : i - seed;
        if (row_word >= 0 && row_word < 4 * parts && row_word % 4 == 1) v |= h;
        a.out[i] = v;
      }
      for (int i = t; i < a.flag_words; i += kThreads) a.flags[i] = 0;
      if (t == 0) *a.mode = 2;
      return;
    }
  }
  if (three_way && !slow && __syncthreads_or(mid_head)) {
    // One row per active CTA. Keep the original CSR location and the planned offsets.
    if (t < 120) {
      reinterpret_cast<int4*>(a.out)[t] = make_int4(0, t % 40, (t / 40) * a.span, a.span);
    }
    for (int i = 480 + t; i < c0; i += kThreads) a.out[i] = a.ctab[i];
    if (t < a.csr_words) a.out[c0 + t] = t < 120 ? t : 120;
    if (t < 3) a.out[c1 + t] = a.ctab[c1 + t];
    if (t == 0) *a.mode = 0;
    return;
  }
#pragma unroll
  for (int k = 0; k < kCopy; ++k) {
    const int i = k * kThreads + t;
    if (i < a.ctab_words) a.out[i] = slow && i >= c0 && i < c1 ? 0 : w[k];
  }
  for (int i = kCopy * kThreads + t; i < a.ctab_words; i += kThreads) {
    a.out[i] = slow && i >= c0 && i < c1 ? 0 : __ldg(a.ctab + i);
  }
  if (slow) {
    for (int i = t; i < a.flag_words; i += kThreads) a.flags[i] = 0;
  }
  if (t == 0) *a.mode = slow;
}

// The probe launch, from device addresses (no tensor conversion per call): ``gate`` f32 [T, H]
// (dense), ``ctab`` int32 (the plan's item table of the C program, ``ctab_words`` words), ``out``
// int32 (the C program's copy, ``out_words`` words: at least ctab's), ``mode`` the int32 mode word
// (outside ``out``), ``flags`` the ZX
// program's flag words (``flag_words``), all on device ``device``; ``rs`` / ``re`` the long
// sequence's token range (the plan's host offsets). The launch goes to the raw CUDA stream
// ``stream`` of that device, after every earlier launch of the stream (no programmatic attribute:
// the earlier call's programs read the route words).
template <bool Isolate>
void Run(int64_t gate, int64_t ctab, int64_t ctab_words, int64_t out, int64_t out_words,
         int64_t flags, int64_t flag_words, int64_t rs, int64_t re, int64_t heads, int64_t total,
         int64_t window, int64_t windows, int64_t bound, int64_t mode, int64_t csr_at,
         int64_t csr_words, int64_t record_cuts, int64_t device, int64_t stream) {
  TVM_FFI_ICHECK(gate != 0 && ctab != 0 && out != 0 && flags != 0 && mode != 0 && mode % 4 == 0)
      << "a null or misaligned probe address";
  TVM_FFI_ICHECK(rs >= 0 && rs <= re && re <= total) << "the probed sequence lies outside the call";
  TVM_FFI_ICHECK(ctab_words <= out_words) << "out too small";
  TVM_FFI_ICHECK(mode < out || mode >= out + 4 * out_words) << "the mode word lies inside out";
  TVM_FFI_ICHECK(csr_at >= 0 && csr_words >= 0 && csr_at + csr_words <= ctab_words)
      << "csr words out of the table";
  TVM_FFI_ICHECK(heads >= 1 && heads <= kMaxHeads) << "the probe reads 1 - 128 heads";
  TVM_FFI_ICHECK(window >= 1 && windows >= 1 && windows <= kMaxWindows)
      << "probe windows out of range (one CTA each in one cluster: 1 - 8)";
  TVM_FFI_ICHECK(flag_words >= 0 && flags % 4 == 0) << "flag words misaligned";
  tvm::ffi::CUDADeviceGuard guard(static_cast<int>(device));
  Args a;
  a.gate = reinterpret_cast<const float*>(gate);
  a.ctab = reinterpret_cast<const int32_t*>(ctab);
  a.out = reinterpret_cast<int32_t*>(out);
  a.ctab_words = static_cast<int32_t>(ctab_words);
  a.csr_at = static_cast<int32_t>(csr_at);
  a.csr_words = static_cast<int32_t>(csr_words);
  a.heads = static_cast<int32_t>(heads);
  // window k starts (len - win) k / (windows - 1) tokens in (the first at the sequence's first
  // token, the last ends at its last)
  const int64_t len = re - rs;
  const int64_t win = window < len ? window : len;
  a.win = static_cast<int32_t>(win);
  a.early = len <= kEarlyTokens ? 1 : 0;
  // One head with three consecutive slow samples can already stall the
  // split. Two samples also occur on short bursts where the split wins.
  a.slow_run = static_cast<int>(windows);
  if (heads == 40 && len >= 8192 && len <= 262144 && windows == 8) {
    a.slow_run = 3;
  }
  for (int k = 0; k < kMaxWindows; ++k) {
    a.start[k] = static_cast<int32_t>(
        rs + (k < windows && windows > 1 ? (len - win) * k / (windows - 1) : 0));
  }
  a.bound = static_cast<int32_t>(bound);
  a.span = 0;
  a.mid_bound = 0;
  if constexpr (Isolate) {
    TVM_FFI_ICHECK(heads == 40 && windows == 8 && window == 64 && rs == 0 && re == total &&
                   !record_cuts && csr_at + csr_words + 6 <= ctab_words);
    // Require approximately 0.99 or faster geometric decay on the other heads.
    a.mid_bound = static_cast<int32_t>(bound < -60816 ? bound : -60816);
  } else {
    const bool short_record =
        record_cuts && len >= 8192 && len <= 14336 && (csr_words == 149 || csr_words == 153);
    const bool sm100_two_wave =
        !record_cuts && csr_words == 149 && csr_at == 1120 && len >= 14337 && len <= 22528;
    if ((short_record || sm100_two_wave) && heads == 40 && windows == 8 && window == 64 &&
        rs == 0 && re == total && csr_at >= 480 && csr_at % 4 == 0 &&
        ctab_words == csr_at + csr_words + 3 && out % 16 == 0) {
      // Three chunks per 64 tokens. Round each third up to the six-chunk split quantum.
      a.span = static_cast<int32_t>(((len + 383) / 384) * 6);
      // The same fixed-point log2 threshold as the split, scaled to a replay of len / 24.
      a.mid_bound = static_cast<int32_t>((-945684LL * 64 * 24) / len);
    }
  }
  a.mode = reinterpret_cast<int32_t*>(mode);
  a.flags = reinterpret_cast<int32_t*>(flags);
  a.flag_words = static_cast<int32_t>(flag_words);
  // one cluster of one CTA per window
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(static_cast<unsigned>(windows), 1, 1);
  config.blockDim = dim3(kThreads, 1, 1);
  config.dynamicSmemBytes = 0;
  config.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeClusterDimension;
  attribute[0].val.clusterDim.x = static_cast<unsigned>(windows);
  attribute[0].val.clusterDim.y = 1;
  attribute[0].val.clusterDim.z = 1;
  config.attrs = attribute;
  config.numAttrs = 1;
  cudaLaunchKernelEx(&config, zx_probe_kernel<Isolate>, a);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << "zx probe launch failed: " << cudaGetErrorString(status);
}

}  // namespace cake_gdp_zx_probe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, cake_gdp_zx_probe::Run<false>);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_isolated, cake_gdp_zx_probe::Run<true>);
