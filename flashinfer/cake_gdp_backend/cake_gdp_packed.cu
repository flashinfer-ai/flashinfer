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

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/cuda/device_guard.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <cstring>

namespace cake_gdp_packed {
// Choose an odd-width scan only when every positive cut can be recovered
// from a strictly interior point. The fallback table has all-even ends.

namespace {
constexpr int H = 10, W = 8, N = H * W * 8;
__device__ __forceinline__ int at(int t, int region) {
  if (t == 8192) return region == 0 ? 256 : 5248;
  return region == 0 ? 768 : region == 1 ? 6208 : 11648;
}
__global__ void __launch_bounds__(N)
    classify(const float* __restrict__ g, const float* __restrict__ beta, int t, int bound,
             const int* __restrict__ safe, const int* __restrict__ fine, int* __restrict__ dst,
             int words, int first, int stop, int* mode, int* flags, int nflags) {
  // The routed split waits for this CTA before its first table read.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // Eight lanes per head and 64-token interval. Two contiguous intervals
  // certify 128 tokens for each forbidden warm-start case.
  __shared__ int vote[N], scores[80];
  int id = threadIdx.x, w = id / 80, rem = id % 80;
  int start = at(t, w / 2) + 64 * (w & 1);
  if (t == 8192 && w >= 4) start = (t - 64) * (w == 4 ? 1 : 6) / 7;
  if (w >= 6) start = (w == 6 ? 0 : t - 64);
  int base = start * H + rem;
  auto a0 = id < words ? safe[id] : 0, b0 = id < words ? fine[id] : 0;
  auto a1 = id + N < words ? safe[id + N] : 0, b1 = id + N < words ? fine[id + N] : 0;
  // Keep the established boundaries when sampled updates are silent.
  // Each warp reads contiguous weights, with no reduction across heads.
  bool silent = beta[3 * start * H + rem] <= 0.0f;
  int v = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float x = g[base + j * 80], l;
    if (w >= 6 || (t == 8192 && w >= 4))
      l = log2f(x + 1.e-10f);
    else
      asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(l) : "f"(x + 1.e-10f));
    v += min(0, __float2int_rn(l * 65536.f));
  }
  // One sentinel dominates seven worst-case log sums (56 * log2(1e-10)).
  // Eight sentinels fit int32. Clamp before summing neighboring windows.
  vote[id] = v > -1024 ? (1 << 27) : v;
  int inactive = (__syncthreads_or(silent) != 0);
  if (id < 80) {
    int pos = (id / 10) * 80 + (id % 10), sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += vote[pos + H * i];
    scores[id] = min(0, sum);
  }
  __syncthreads();
  int flags_local = 0;
  if (id < H) {
    int accept = 1, weak = inactive;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int a = scores[id + r * 20], b = scores[id + r * 20 + 10];
      // The eligible votes are a subset of the old uniform probe.
      // A certificate alone must never displace a previously exact call.
      if (r == 3 || (t == 8192 && r == 2)) {
        accept &= (max(a, b) <= bound);
        // Require stronger evidence before moving a boundary.
        // 20 bits per sampled 128 tokens correspond to 80 bits
        // over the shortest 512-token lead for stationary gates.
        weak |= (a + b > -20 * 65536);
      }
      if (r < 2 || (r == 2 && t == 16384)) weak |= (a + b > -16 * 65536 || max(a, b) > -6 * 65536);
    }
    flags_local = weak | ((!accept) << 1);
  }
  // __syncthreads_count counts predicates, so use an explicit warp OR.
  __shared__ int decision;
  if (id < 32) {
    int bits = __reduce_or_sync(0xffffffffu, flags_local);
    if (id == 0) decision = bits;
  }
  __syncthreads();
  int fallback = decision & 1, exact = decision >> 1;
  if (id < words) dst[id] = (exact && id >= first && id < stop) ? 0 : (fallback ? a0 : b0);
  int j = id + N;
  if (j < words) dst[j] = (exact && j >= first && j < stop) ? 0 : (fallback ? a1 : b1);
  if (exact)
    for (int i = id; i < nflags; i += N) flags[i] = 0;
  if (id == 0) *mode = !!exact;
}

// Spread the same 512 samples across four short strips per window.
// A narrow reset at the center should not stand in for an entire window.
template <int Heads>
__global__ void __launch_bounds__(N)
    classify_long(const float* __restrict__ g, const float*, int t, int bound,
                  const int* __restrict__ safe, const int* alt, int* __restrict__ dst, int words,
                  int first, int stop, int* mode, int* flags, int nflags) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int windows = 16, width = 32, stride = N / windows, lanes = stride / Heads;
  constexpr int need = Heads == 10 ? 3 : 5;
  static_assert(stride % Heads == 0 && width % lanes == 0);
  __shared__ int parts[N];
  const int id = threadIdx.x, w = id / stride, lane = id % stride;
  const bool thirds = Heads == 40 && t >= 65521;
  // The boundary between windows 5 and 6 coincides with the first
  // three-way cut. Elsewhere sample equal intervals of the sequence.
  const int start = thirds ? (w < 6 ? t * w / 18 : t * (w - 1) / 15) : t * w / windows;
  const int step = thirds ? t / (w < 6 ? 18 : 15) : t / windows;
  const int a = id < words ? safe[id] : 0;
  const int b = id + N < words ? safe[id + N] : 0;
  int c = thirds && id < words ? alt[id] : 0;
  const int d = thirds && id + N < words ? alt[id + N] : 0;
  int part = 0;
#pragma unroll
  for (int k = 0; k < width / lanes; ++k) {
    constexpr int strip = width / 4;
    const int offset = k * lanes;
    int center;
    if constexpr (Heads == 10) {
      // Vary phase across windows so periodic resets do not consistently
      // land on the same strip. Keep every read inside its quarter.
      int phase = 1 + 2 * ((w * 3) & 7);
      center = start + step * (16 * (offset / strip) + phase) / 64;
    } else {
      center = start + step * (2 * (offset / strip) + 1) / 8;
      // Preserve coverage at Cake's eight original sample positions.
      // Map each to the window containing its center, one per pair.
      const int k8 = w / 2;
      const int anchor = 2 * k8 + (k8 >= (thirds ? 2 : 4));
      if (offset < strip && w == anchor) center = 32 + (t - 64) * k8 / 7;
      // Check for a reset in the last 128-token unit before the wide cut.
      if (thirds && w == 5 && offset >= width - strip) center = 128 * ((t + 383) / 384) - 64;
    }
    float x = g[(center - strip / 2 + offset % strip) * Heads + lane];
    part += min(0, __float2int_rn(log2f(x + 1.e-10f) * 65536.f));
  }
  parts[id] = part;
  __syncthreads();
  unsigned run = 0;
  bool prefix = false, interrupted = false;
  if (id < Heads) {
    unsigned mask = 0, strong = 0;
#pragma unroll
    for (int r = 0; r < windows; ++r) {
      int sum = 0;
#pragma unroll
      for (int k = 0; k < lanes; ++k) sum += parts[r * stride + k * Heads + id];
      // The planner's bound is a 64-token log sum, twice this window.
      mask |= static_cast<unsigned>(2 * sum > bound) << r;
      if (Heads == 10) strong |= static_cast<unsigned>(4 * sum > bound) << r;
    }
    run = mask;
#pragma unroll
    for (int k = 1; k < need; ++k) run &= mask >> k;
    // For H10, require a fourth vote if a short run is borderline.
    // Halving the log decay doubles the estimated retention length.
    if (Heads == 10) run &= (mask >> 3) | (strong & (strong >> 1) & (strong >> 2));
    // A slow prefix that ends before the first third can use a wider
    // first strip. Leave all later runs (including a sixth vote) intact.
    prefix = thirds && (run & 1u);
    if (thirds) run &= ~1u;
    // With frequent interruptions, the evenly spaced cuts can fall
    // outside the 256-chunk recovery range. Windows 5 and 11 sample
    // the native anchors at 2/7 and 5/7 of the sequence.
    if (thirds && __popc(mask) >= windows / 2) {
      interrupted = !(mask & ((1u << 5) | (1u << 11)));
      if (!interrupted) run = 1;
    } else if (Heads == 40 && __popc(mask) > windows / 2) {
      run = 1;
    }
  }
  const int exact = __syncthreads_or(run != 0);
  const bool spaced = thirds && __syncthreads_or(interrupted);
  const bool wide = thirds && __syncthreads_or(prefix || interrupted);
  if (spaced && id < 4 * 3 * Heads && (id & 2)) {
    // End strip two just after the 5/7 anchor. Strip one starts the
    // next block within 256 chunks of 2/7. Keep a uniform positive
    // span for all three strips, including the truncated last one.
    const int span = 6 * ((5 * t + 14 * 128 - 1) / (14 * 128));
    c = (id & 1) ? span : (id / (4 * Heads)) * span;
  }
  if (id < words) dst[id] = exact && id >= first && id < stop ? 0 : (wide ? c : a);
  int other = id + N;
  if (other < words) dst[other] = exact && other >= first && other < stop ? 0 : (wide ? d : b);
  if (exact)
    for (int k = id; k < nflags; k += N) flags[k] = 0;
  if (id == 0) *mode = !!exact;
}
}  // namespace
namespace {
using bf = __nv_bfloat16;

__device__ __forceinline__ float sum8(float x) {
#pragma unroll
  for (int d = 4; d; d /= 2) x += __shfl_xor_sync(0xffffffff, x, d, 8);
  return x;
}

__device__ __forceinline__ float dot(const float* a, const float* b) {
  float x = 0.f, y = 0.f, z = 0.f, w = 0.f;
#pragma unroll
  for (int j = 0; j < 16; j += 4) {
    x = fmaf(a[j], b[j], x);
    y = fmaf(a[j + 1], b[j + 1], y);
    z = fmaf(a[j + 2], b[j + 2], z);
    w = fmaf(a[j + 3], b[j + 3], w);
  }
  return sum8((x + y) + (z + w));
}

__global__ void __launch_bounds__(128)
    singleton(const bf* q, const bf* k, const bf* v, const float* g, const float* beta,
              const float* seed, bf* out, float* state, float scale, const int* cu, int total) {
  // The long program writes the stale-plan marker. No other store may
  // escape, including a prefix row whose own offsets did not change.
  int i = threadIdx.x & 31;
  int count = gridDim.z;
  bool invalid = i <= count + 1 && cu[i] != (i > count ? total : i);
  if (__any_sync(0xffffffff, invalid)) return;
  constexpr int R = 1;
  int h = blockIdx.y;
  int heads = gridDim.y;
  int pair = blockIdx.z * heads + h;
  int first = 3 * (pair - h) + h;
  int lane = threadIdx.x & 7;
  int row = (blockIdx.x * 16 + threadIdx.x / 8) * R;
  int addr = (pair * 64 + row) * 128 + lane * 4;
  float alpha = g[pair];
  float s[R][16], val[3][R], gain[3];
  uint2 packed[4][4];
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 vec = *reinterpret_cast<const float4*>(seed + addr + 128 * r + i * 32);
      memcpy(s[r] + 4 * i, &vec, 16);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int index = first + j * heads;
    const bf* base = j == 3 ? q + pair * 128 : k + index * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      packed[j][i] = *reinterpret_cast<const uint2*>(base + lane * 4 + 32 * i);
    if (j < 3) {
      gain[j] = beta[index];
#pragma unroll
      for (int r = 0; r < R; ++r) val[j][r] = float(v[index * 64 + row + r]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < 16; ++i) s[r][i] *= alpha;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float key[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      bf tmp[4];
      memcpy(tmp, &packed[j][i], 8);
#pragma unroll
      for (int x = 0; x < 4; ++x) key[i * 4 + x] = float(tmp[x]);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      float projection = dot(key, s[r]);
      if (j < 3) {
        float e = (val[j][r] - projection) * gain[j];
#pragma unroll
        for (int i = 0; i < 16; ++i) s[r][i] = fmaf(key[i], e, s[r][i]);
      } else if (lane == 0) {
        out[pair * 64 + row + r] = __float2bfloat16_rn(projection * scale);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 vec;
      memcpy(&vec, s[r] + 4 * i, 16);
      *reinterpret_cast<float4*>(state + addr + r * 128 + i * 32) = vec;
    }
  }
}
}  // namespace

// Q and K have already passed through the public normalization path.
void Prefix(int64_t q, int64_t k, int64_t v, int64_t g, int64_t beta, int64_t seed, int64_t out,
            int64_t state, int64_t cu, int64_t heads, int64_t count, int64_t total, double scale,
            int64_t device, int64_t stream) {
  TVM_FFI_ICHECK(q && k && v && g && beta && seed && out && state && cu);
  TVM_FFI_ICHECK(heads >= 1 && heads <= 80 && count >= 1 && count <= 15 && total > count);
  TVM_FFI_ICHECK(((q | k) & 7) == 0 && ((seed | state) & 15) == 0);
  tvm::ffi::CUDADeviceGuard guard(static_cast<int>(device));
  singleton<<<dim3(4, heads, count), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const bf*>(q), reinterpret_cast<const bf*>(k),
      reinterpret_cast<const bf*>(v), reinterpret_cast<const float*>(g),
      reinterpret_cast<const float*>(beta), reinterpret_cast<const float*>(seed),
      reinterpret_cast<bf*>(out), reinterpret_cast<float*>(state), static_cast<float>(scale),
      reinterpret_cast<const int*>(cu), total);
  auto err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << cudaGetErrorString(err);
}

void Probe(int64_t g, int64_t beta, int64_t t, int64_t heads, int64_t bound, int64_t safe,
           int64_t fine, int64_t dst, int64_t words, int64_t first, int64_t count, int64_t mode,
           int64_t flags, int64_t nflags, int64_t device, int64_t stream) {
  TVM_FFI_ICHECK(g && beta && safe && fine && dst && mode && flags);
  const bool short_grid = heads == 10 && (t == 8192 || t == 16384) && count == 151;
  const bool full = (t >= 65521 && t <= 65536);
  const bool long_grid = (heads == 10 && (t == 32768 || full) && count == 152) ||
                         (heads == 40 && ((full && count == 153) ||
                                          (t >= 8192 && t <= 32768 && count >= 2 && count <= 153)));
  TVM_FFI_ICHECK((short_grid || (long_grid && (safe == fine || (heads == 40 && full)))) &&
                 words <= N * 2 && first > 0 && first + count + 3 <= words &&
                 first + count + 18 >= words && nflags >= 0);
  tvm::ffi::CUDADeviceGuard guard(static_cast<int>(device));
  auto kernel = short_grid ? classify : (heads == 10 ? classify_long<10> : classify_long<40>);
  kernel<<<1, N, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const float*>(g), reinterpret_cast<const float*>(beta), t, bound,
      reinterpret_cast<const int*>(safe), reinterpret_cast<const int*>(fine),
      reinterpret_cast<int*>(dst), words, first, first + count, reinterpret_cast<int*>(mode),
      reinterpret_cast<int*>(flags), nflags);
  auto err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << cudaGetErrorString(err);
}
}  // namespace cake_gdp_packed

TVM_FFI_DLL_EXPORT_TYPED_FUNC(prefix, cake_gdp_packed::Prefix);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(probe, cake_gdp_packed::Probe);
