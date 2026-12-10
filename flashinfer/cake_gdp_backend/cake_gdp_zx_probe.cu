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
// last, for every head, and decides the call's mode: slow (1) when some head's log2 decay reaches
// the threshold in none of its windows (a head slow throughout), fast (0) otherwise, so a call
// takes the ZX program as soon as one head's gates are slow in every probed part: such a head sets
// the plan's time (its rows run without saturated cuts), and the ZX program's time does not depend
// on the gates. Each token's term is ``min(0, rn(log2(g + 1e-10) 65536))`` and a (window, head) sum
// is an integer, so the decision depends on the gates alone (any order, any launch). CTA 0 then
// writes the call's route words: the C program's item table, copied from the plan's (on a slow call
// with every CTA's item list empty: the C program runs no item and writes nothing), and the mode
// word after the ZX program's tensormap slots, which the ZX program reads (on a fast call it
// returns at once). On a slow call it also zeroes the ZX program's flag words, which that launch
// leaves zero again.
//
// CTA k sums window k: thread t reads head t % H at tokens r, r + R, ... of the window (r = t / H,
// R = kThreads / H token groups), so a warp reads consecutive words, and each CTA loads its gates
// (CTA 0 also the item table) in one round trip. Each CTA stores its window's mask of the heads
// that reach the threshold into CTA 0's shared memory (distributed shared memory, a slot per
// window: no zeroing; after a first cluster barrier, which every CTA passes once all have started),
// arrives on a second one and exits; CTA 0 waits on it and ORs the masks.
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
  int32_t* mode;               // the mode word (after the ZX program's tensormap slots)
  int32_t start[kMaxWindows];  // each window's first token (the host's)
};

__device__ __forceinline__ int term(float g) {
  const int v = __float2int_rn(log2f(g + 1e-10f) * 65536.0f);
  return v < 0 ? v : 0;
}

__global__ void __launch_bounds__(kThreads) zx_probe_kernel(Args a) {
  __shared__ int sums[kMaxHeads];
  __shared__ uint32_t masks[kMaxWindows][kMaxHeads / 32];  // CTA 0's: each window's fast heads
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int t = threadIdx.x;
  const int H = a.heads;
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
    // warp w's mask: the heads 32 w .. 32 w + 31 whose window sum reaches the bound
    const uint32_t m = __ballot_sync(0xffffffffu, t < H && sums[t] <= a.bound);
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
  // a head is slow throughout when none of its windows reaches the bound
  int slow_head = 0;
  if (t < H) {
    uint32_t any = 0;
    for (int k = 0; k < static_cast<int>(gridDim.x); ++k) any |= masks[k][t >> 5];
    slow_head = (any >> (t & 31)) & 1u ? 0 : 1;
  }
  const int slow = __syncthreads_or(slow_head);
  // a longer call's C program may launch now
  if (!a.early) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // the item table, on a slow call with every CTA's item list empty
  const int c0 = a.csr_at;
  const int c1 = a.csr_at + a.csr_words;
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
void Run(int64_t gate, int64_t ctab, int64_t ctab_words, int64_t out, int64_t out_words,
         int64_t flags, int64_t flag_words, int64_t rs, int64_t re, int64_t heads, int64_t total,
         int64_t window, int64_t windows, int64_t bound, int64_t mode, int64_t csr_at,
         int64_t csr_words, int64_t device, int64_t stream) {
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
  for (int k = 0; k < kMaxWindows; ++k) {
    a.start[k] = static_cast<int32_t>(
        rs + (k < windows && windows > 1 ? (len - win) * k / (windows - 1) : 0));
  }
  a.bound = static_cast<int32_t>(bound);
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
  cudaLaunchKernelEx(&config, zx_probe_kernel, a);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << "zx probe launch failed: " << cudaGetErrorString(status);
}

}  // namespace cake_gdp_zx_probe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, cake_gdp_zx_probe::Run);
