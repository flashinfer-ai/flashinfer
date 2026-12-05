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

// The probe of a routed Cake GDP prefill call (ZX ROUTE in the registry): one CTA reads the gates
// of the call's long sequence (tokens ``rs .. re``, from the plan's host offsets) over ``windows``
// windows of ``window`` tokens spread evenly from its first token to its last, for four heads
// (``w H / 4``, w < 4), and decides the call's mode: fast (0) when the log2 decay of any probed
// (window, head) pair reaches the threshold, slow (1) otherwise, so a sequence whose gates are fast
// in any probed part takes the C program.  Each token's term is ``min(0, rn(log2(g + 1e-10)
// 65536))`` and a pair's sum is an integer, so the decision depends on the gates alone (any order,
// any launch).  The CTA then writes the call's route words: the C program's item table, copied
// from the plan's (on a slow call with every CTA's item list empty: the C program runs no item and
// writes nothing), and the mode word after the ZX program's tensormap slots, which the ZX program
// reads (on a fast call it returns at once).  On a slow call it also zeroes the ZX program's flag
// words, which that launch leaves zero again.
//
// The C program is the probe's programmatic dependent (PDL): the probe lets it launch once the mode
// is decided, so the C program's prologue runs beside the probe's stores, and it waits for the
// probe's completion (griddepcontrol.wait) before its first read of a route word. The probe loads
// its gates and the item table in one round trip (no load depends on another).

#include <cuda_runtime.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#include <cstdint>

namespace cake_gdp_zx_probe {

constexpr int kThreads =
    256;  // eight warps: warp w probes head (w % 4) H / 4 over windows of parity w / 4
constexpr int kCopy = 8;    // item table words per thread loaded with the gates
constexpr int kWin = 4;     // windows per warp loaded with the table words (windows <= 8)
constexpr int kRounds = 2;  // 32-token rounds per window loaded with them (window <= 64)
constexpr int kMaxWindows = 16;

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
  int32_t windows;             // probe windows, spread evenly over the sequence
  int32_t bound;               // fast iff a head's fixed-point sum <= bound
  int32_t* mode;               // the mode word (after the ZX program's tensormap slots)
  int32_t start[kMaxWindows];  // each window's first token (the host's)
};

__device__ __forceinline__ int term(float g) {
  const int v = __float2int_rn(log2f(g + 1e-10f) * 65536.0f);
  return v < 0 ? v : 0;
}

// window k's first token (k < kMaxWindows; a select over the parameter words, no local copy)
__device__ __forceinline__ int window_start(const Args& a, int k) {
  int s = 0;
#pragma unroll
  for (int m = 0; m < kMaxWindows; ++m) s = m == k ? a.start[m] : s;
  return s;
}

// the sum of window k's terms over this lane's tokens from round j0 on (the rounds past the
// registers)
__device__ __forceinline__ int window_rest(const Args& a, int k, int head, int lane, int j0) {
  const int s = window_start(a, k);
  int part = 0;
  for (int t = lane + 32 * j0; t < a.win; t += 32) {
    part += term(__ldg(a.gate + static_cast<int64_t>(s + t) * a.heads + head));
  }
  return part;
}

__global__ void __launch_bounds__(kThreads) zx_probe_kernel(Args a) {
  __shared__ int fast_any;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (threadIdx.x == 0) fast_any = 0;
  const int head = (warp & 3) * a.heads / 4;
  const int first = warp >> 2;  // this warp's windows: first, first + 2, ...
  // one round trip: the table's first kCopy words of each thread and the first kRounds rounds of
  // this warp's first kWin windows (1 = no term)
  int32_t w[kCopy];
#pragma unroll
  for (int k = 0; k < kCopy; ++k) {
    const int i = k * kThreads + threadIdx.x;
    w[k] = i < a.ctab_words ? __ldg(a.ctab + i) : 0;
  }
  float g[kWin][kRounds];
#pragma unroll
  for (int i = 0; i < kWin; ++i) {
    const int k = first + 2 * i;
    const int s = window_start(a, k);
#pragma unroll
    for (int j = 0; j < kRounds; ++j) {
      const int t = lane + 32 * j;
      g[i][j] = k < a.windows && t < a.win
                    ? __ldg(a.gate + static_cast<int64_t>(s + t) * a.heads + head)
                    : 1.0f;
    }
  }
  int fast = 0;
#pragma unroll
  for (int i = 0; i < kWin; ++i) {
    const int k = first + 2 * i;
    if (k < a.windows) {
      int part = 0;
#pragma unroll
      for (int j = 0; j < kRounds; ++j) part += term(g[i][j]);
      if (a.win > 32 * kRounds) part += window_rest(a, k, head, lane, kRounds);
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) part += __shfl_xor_sync(0xffffffffu, part, sh);
      fast |= part <= a.bound ? 1 : 0;
    }
  }
  // the windows past the registers (more than 2 kWin windows)
  for (int k = first + 2 * kWin; k < a.windows; k += 2) {
    int part = window_rest(a, k, head, lane, 0);
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) part += __shfl_xor_sync(0xffffffffu, part, sh);
    fast |= part <= a.bound ? 1 : 0;
  }
  if (lane == 0 && fast) atomicOr(&fast_any, 1);
  __syncthreads();
  const int slow = fast_any ? 0 : 1;
  // the C program (this launch's programmatic dependent) may launch now: it reads no route word
  // before its grid dependency wait, which returns after this launch completes (a trigger at the
  // kernel's start lands the C program's CTAs earlier, and the routed call's ZX launch after the C
  // program then costs more)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // the item table, on a slow call with every CTA's item list empty
  const int c0 = a.csr_at;
  const int c1 = a.csr_at + a.csr_words;
#pragma unroll
  for (int k = 0; k < kCopy; ++k) {
    const int i = k * kThreads + threadIdx.x;
    if (i < a.ctab_words) a.out[i] = slow && i >= c0 && i < c1 ? 0 : w[k];
  }
  for (int i = kCopy * kThreads + threadIdx.x; i < a.ctab_words; i += kThreads) {
    a.out[i] = slow && i >= c0 && i < c1 ? 0 : __ldg(a.ctab + i);
  }
  if (slow) {
    for (int i = threadIdx.x; i < a.flag_words; i += kThreads) a.flags[i] = 0;
  }
  if (threadIdx.x == 0) *a.mode = slow;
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
  TVM_FFI_ICHECK(heads >= 4) << "the probe reads four heads";
  TVM_FFI_ICHECK(window >= 1 && windows >= 1 && windows <= kMaxWindows)
      << "probe windows out of range";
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
  a.windows = static_cast<int32_t>(windows);
  for (int k = 0; k < kMaxWindows; ++k) {
    a.start[k] = static_cast<int32_t>(
        rs + (k < windows && windows > 1 ? (len - win) * k / (windows - 1) : 0));
  }
  a.bound = static_cast<int32_t>(bound);
  a.mode = reinterpret_cast<int32_t*>(mode);
  a.flags = reinterpret_cast<int32_t*>(flags);
  a.flag_words = static_cast<int32_t>(flag_words);
  zx_probe_kernel<<<1, kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(a);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << "zx probe launch failed: " << cudaGetErrorString(status);
}

}  // namespace cake_gdp_zx_probe

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, cake_gdp_zx_probe::Run);
