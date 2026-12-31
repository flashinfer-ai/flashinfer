/*
 * SM8x (cc 8.0 - 8.9) DSA indexer logits, ragged (prefill) form.
 *
 *   s[t, j] = k_scale[j] * sum_h w[t, h] * relu(q[t, h] . k[j]),   H = 8, D = 128
 *
 * q, k are FP8 e4m3 (converted to normal fp16 values holding value * 2^-4, NaN preserved;
 * the 2^-8 on q . k is restored by loading w * 2^8, compiled without FTZ; see
 * dsa_indexer_sm80_common.cuh).  The dot products run on mma.sync m16n8k16 fp16 with
 * fp32 accumulation: keys are the MMA M dimension, the 8 heads of one token the N dimension.
 * The D axis is permuted identically for q and k (the sum is permutation invariant).
 */
#include <atomic>
#include <climits>

#include "dsa_indexer_sm80_common.cuh"
#include "tvm_ffi_utils.h"

namespace dsa_sm80 {

constexpr int kTQ = 32;  // tokens per CTA
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kKT = 16;       // keys per warp tile (MMA M)
constexpr int kTokGroup = 4;  // tokens reduced together (quad reduce-scatter)

// Per-token store record, built once per CTA: a store of key `key` is valid iff 0 <= key - lo < len
// and goes to row[key - lo], where row points at the output column of key `lo` (inside the token's
// output row whenever len > 0, so every pointer formed from a valid key stays inside the output
// tensor).
struct alignas(16) TokOut {
  float* row;
  int lo;
  int len;
};

struct Smem {
  // [token][c][lane] -> B fragment (2 x half2) of head g=lane/4, slot set t=lane%4
  uint2 qs[kTQ * 8 * 32];
  float2 ws[kTQ * 4];          // [token][t] -> 2^8 * w[token][2t], 2^8 * w[token][2t+1]
  int2 win[kTQ];               // [token] (ks, ke), empty when the row is out of range or ke <= ks
  TokOut rec[kTQ];             // [token] store record, len == 0 when nothing is stored
  int2 gwin[kTQ / kTokGroup];  // union window of each token group
  int2 cta_range;
};
constexpr size_t kSmemBytes = sizeof(Smem);

struct Params {
  const uint8_t* q;      // [M, 8, 128]
  const uint8_t* k;      // [N, 128]
  const float* k_scale;  // [N]
  const float* w;        // [M, 8]
  const int32_t* ks;     // [M]
  const int32_t* ke;     // [M]
  float* out;            // [M, W], row pitch ldo
  int64_t ldo;
  int M, N, W;
  int abs_cols;  // 1: column = key, 0: column = key - ks
};

__global__ void __launch_bounds__(kThreads, 1)
    dsa_indexer_logits_ragged_kernel(const Params p, int num_splits) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;

  // largest row blocks first (causal windows: block b has about b * kTQ keys)
  const int nblk = (p.M + kTQ - 1) / kTQ;
  const int r0 = (nblk - 1 - blockIdx.x) * kTQ;

  // --- windows, weights ---
  if (tid < kTQ) {
    int r = r0 + tid;
    int2 wn = make_int2(0, 0);
    TokOut tr;
    tr.row = p.out;
    tr.lo = 0;
    tr.len = 0;
    if (r < p.M) {
      // keys exist in [0, N): clamp so out-of-range bounds can neither read outside k
      // nor overflow the split arithmetic below
      const int s = max(__ldg(p.ks + r), 0), e = min(__ldg(p.ke + r), p.N);
      if (e > s) {
        wn = make_int2(s, e);
        const int cb = p.abs_cols ? 0 : s;  // column = key - cb
        tr.lo = s;
        tr.len = max((int)min((int64_t)e, (int64_t)cb + p.W) - s, 0);
        // len > 0 means column s - cb < W, so this pointer is inside row r of out
        if (tr.len > 0) tr.row = p.out + ((int64_t)r * p.ldo + (s - cb));
      }
    }
    sm.win[tid] = wn;
    sm.rec[tid] = tr;
  }
  for (int i = tid; i < kTQ * 4; i += kThreads) {
    int tok = i >> 2, tt = i & 3, r = r0 + tok;
    float2 v = make_float2(0.f, 0.f);
    if (r < p.M) {
      // 2^8 * w (exact) undoes the 2^-8 the fp16 operands put on q . k, so w * relu(acc) is
      // bit-identical to w * relu(q . k); contract: |w| <= FLT_MAX / 2^8
      v.x = __ldg(p.w + (int64_t)r * kH + 2 * tt) * 256.f;
      v.y = __ldg(p.w + (int64_t)r * kH + 2 * tt + 1) * 256.f;
    }
    sm.ws[i] = v;
  }
  // --- q -> fp16 fragments ---
  for (int i = tid; i < kTQ * 2 * 32; i += kThreads) {
    int tok = i >> 6, h = (i >> 5) & 1, ln = i & 31;
    int gg = ln >> 2, tt = ln & 3, r = r0 + tok;
    uint4 x = make_uint4(0, 0, 0, 0);
    if (r < p.M)
      x = __ldg(
          reinterpret_cast<const uint4*>(p.q + ((int64_t)r * kH + gg) * kD + 64 * h + 16 * tt));
    uint32_t xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      uint2 f;
      cvt_word(xs[cc], f.x, f.y);
      sm.qs[(tok * 8 + 4 * h + cc) * 32 + ln] = f;
    }
  }
  __syncthreads();
  if (warp == 0) {
    int mn = INT_MAX, mx = 0;
    {
      int2 wn = sm.win[lane];
      if (wn.y > wn.x) {
        mn = wn.x;
        mx = wn.y;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
      mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    if (lane == 0) sm.cta_range = make_int2(mn, mx);
    if (lane < kTQ / kTokGroup) {
      int gmn = INT_MAX, gmx = 0;
#pragma unroll
      for (int j = 0; j < kTokGroup; ++j) {
        int2 wn = sm.win[lane * kTokGroup + j];
        if (wn.y > wn.x) {
          gmn = min(gmn, wn.x);
          gmx = max(gmx, wn.y);
        }
      }
      sm.gwin[lane] = make_int2(gmn, gmx);
    }
  }
  __syncthreads();
  const int64_t kmin = sm.cta_range.x, kmax = sm.cta_range.y;
  if (kmax <= kmin) return;
  const int64_t chunk = (((kmax - kmin) + num_splits - 1) / num_splits + 63) & ~63LL;
  const int64_t base = kmin + (int64_t)blockIdx.y * chunk;
  const int64_t end = min(kmax, base + chunk);
  if (base >= end) return;

  // --- key tiles: warp w handles tiles w, w + 4, ... of 16 keys ---
  for (int64_t kb = base + (int64_t)warp * kKT; kb < end; kb += (int64_t)kWarps * kKT) {
    // A fragments: key rows kb+g and kb+g+8
    uint32_t A[8][4];
    {
      uint4 raw[4];
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        int key = kb + g + 8 * rr;
        if (key < p.N) {
          const uint4* src = reinterpret_cast<const uint4*>(p.k + (int64_t)key * kD);
          raw[2 * rr] = __ldg(src + t);
          raw[2 * rr + 1] = __ldg(src + 4 + t);
        } else {
          raw[2 * rr] = make_uint4(0, 0, 0, 0);
          raw[2 * rr + 1] = make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        int hh = c >> 2, cc = c & 3;
        auto pick = [&](const uint4& u) {
          return cc == 0 ? u.x : cc == 1 ? u.y : cc == 2 ? u.z : u.w;
        };
        uint32_t xr0 = pick(raw[hh]), xr1 = pick(raw[2 + hh]);
        uint32_t lo0, hi0, lo1, hi1;
        cvt_word(xr0, lo0, hi0);
        cvt_word(xr1, lo1, hi1);
        A[c][0] = lo0;  // row g,   slots 2t,2t+1
        A[c][1] = lo1;  // row g+8, slots 2t,2t+1
        A[c][2] = hi0;  // row g,   slots 2t+8,2t+9
        A[c][3] = hi1;  // row g+8, slots 2t+8,2t+9
      }
    }
    int key0 = kb + g, key1 = kb + g + 8;
    float ksc0 = key0 < p.N ? __ldg(p.k_scale + key0) : 0.f;
    float ksc1 = key1 < p.N ? __ldg(p.k_scale + key1) : 0.f;

#pragma unroll 1
    for (int gi = 0; gi < kTQ / kTokGroup; ++gi) {
      int2 gw = sm.gwin[gi];
      if (!(kb < gw.y && kb + kKT > gw.x)) continue;  // warp-uniform
      float acc[kTokGroup][4];
#pragma unroll
      for (int j = 0; j < kTokGroup; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
#pragma unroll
        for (int j = 0; j < kTokGroup; ++j) {
          uint2 b = sm.qs[((gi * kTokGroup + j) * 8 + c) * 32 + lane];
          mma16816(acc[j], A[c], b.x, b.y);
        }
      }
      // relu, weights, sum over the two heads of this lane
      float v[kTokGroup][2];
#pragma unroll
      for (int j = 0; j < kTokGroup; ++j) {
        float2 wv = sm.ws[(gi * kTokGroup + j) * 4 + t];
        v[j][0] = relu_nan(acc[j][0]) * wv.x + relu_nan(acc[j][1]) * wv.y;
        v[j][1] = relu_nan(acc[j][2]) * wv.x + relu_nan(acc[j][3]) * wv.y;
      }
      // quad reduce-scatter: lane t ends with the full sum of token j = t
      const bool b1 = (t >> 1) & 1, b0 = t & 1;
      float kept[2][2];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          float keep = b1 ? v[2 + kk][r] : v[kk][r];
          float send = b1 ? v[kk][r] : v[2 + kk][r];
          kept[kk][r] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }
      float res[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float keep = b0 ? kept[1][r] : kept[0][r];
        float send = b0 ? kept[0][r] : kept[1][r];
        res[r] = keep + __shfl_xor_sync(0xffffffffu, send, 1);
      }
      const TokOut tr = sm.rec[gi * kTokGroup + t];
      const int d = key0 - tr.lo;  // a pointer is formed only inside the guards below
      const unsigned n = (unsigned)tr.len;
      if ((unsigned)d < n) {
        float* o = tr.row + d;
        __builtin_assume(__isGlobal(o));  // keep the stores global
        *o = res[0] * ksc0;
      }
      if ((unsigned)(d + 8) < n) {  // key1 = key0 + 8; modular wrap is the exact signed test
        float* o = tr.row + (d + 8);
        __builtin_assume(__isGlobal(o));
        *o = res[1] * ksc1;
      }
    }
  }
}

}  // namespace dsa_sm80

void dsa_indexer_logits_sm80_ragged(TensorView q, TensorView k, TensorView k_scale, TensorView w,
                                    TensorView row_starts, TensorView row_ends, TensorView out,
                                    int64_t num_splits, int64_t abs_cols) {
  using namespace dsa_sm80;
  CHECK_CUDA(q);
  CHECK_DEVICE(q, k);
  CHECK_DEVICE(q, k_scale);
  CHECK_DEVICE(q, w);
  CHECK_DEVICE(q, row_starts);
  CHECK_DEVICE(q, row_ends);
  CHECK_DEVICE(q, out);
  TVM_FFI_ICHECK_EQ(q.ndim(), 3) << "q must be [M, 8, 128]";
  TVM_FFI_ICHECK_EQ(q.size(1), kH);
  TVM_FFI_ICHECK_EQ(q.size(2), kD);
  TVM_FFI_ICHECK_EQ(k.ndim(), 2);
  TVM_FFI_ICHECK_EQ(k.size(1), kD);
  TVM_FFI_ICHECK_EQ(q.dtype().bits, 8);
  TVM_FFI_ICHECK_EQ(k.dtype().bits, 8);
  CHECK_CONTIGUOUS(q);
  CHECK_CONTIGUOUS(k);
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0)
      << "q must be 16-byte aligned";
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0)
      << "k must be 16-byte aligned";
  CHECK_INPUT_AND_TYPE(k_scale, dl_float32);
  CHECK_INPUT_AND_TYPE(w, dl_float32);
  CHECK_INPUT_AND_TYPE(row_starts, dl_int32);
  CHECK_INPUT_AND_TYPE(row_ends, dl_int32);
  TVM_FFI_ICHECK_EQ(out.ndim(), 2);
  TVM_FFI_ICHECK(out.dtype() == dl_float32) << "out must be float32";
  TVM_FFI_ICHECK_EQ(out.stride(1), 1) << "out needs a unit column stride";
  TVM_FFI_ICHECK(out.size(0) <= 1 || out.stride(0) >= out.size(1)) << "out rows must not overlap";
  const int M = q.size(0), N = k.size(0);
  TVM_FFI_ICHECK_EQ(w.ndim(), 2);
  TVM_FFI_ICHECK_EQ(w.size(0), M);
  TVM_FFI_ICHECK_EQ(w.size(1), kH);
  TVM_FFI_ICHECK_EQ(k_scale.ndim(), 1);
  TVM_FFI_ICHECK_EQ(k_scale.size(0), N);
  TVM_FFI_ICHECK_EQ(row_starts.ndim(), 1);
  TVM_FFI_ICHECK_EQ(row_starts.size(0), M);
  TVM_FFI_ICHECK_EQ(row_ends.ndim(), 1);
  TVM_FFI_ICHECK_EQ(row_ends.size(0), M);
  TVM_FFI_ICHECK_EQ(out.size(0), M);
  TVM_FFI_ICHECK(num_splits >= 1 && num_splits <= 65535);
  const int dev = q.device().device_id;
  TVM_FFI_ICHECK(dev >= 0);
  ffi::CUDADeviceGuard device_guard(dev);
  cudaStream_t stream = get_stream(q.device());
  if (M == 0 || N == 0 || out.size(1) == 0) return;

  Params p;
  p.q = static_cast<const uint8_t*>(q.data_ptr());
  p.k = static_cast<const uint8_t*>(k.data_ptr());
  p.k_scale = static_cast<const float*>(k_scale.data_ptr());
  p.w = static_cast<const float*>(w.data_ptr());
  p.ks = static_cast<const int32_t*>(row_starts.data_ptr());
  p.ke = static_cast<const int32_t*>(row_ends.data_ptr());
  p.out = static_cast<float*>(out.data_ptr());
  p.ldo = out.stride(0);
  p.M = M;
  p.N = N;
  p.W = out.size(1);
  p.abs_cols = static_cast<int>(abs_cols);

  // the dynamic shared memory limit is a per-device attribute of the kernel
  constexpr int kMaxDevices = 64;
  static std::atomic<bool> attr_set[kMaxDevices];
  if (dev >= kMaxDevices || !attr_set[dev].load(std::memory_order_acquire)) {
    cudaError_t e =
        cudaFuncSetAttribute(dsa_indexer_logits_ragged_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemBytes);
    TVM_FFI_ICHECK(e == cudaSuccess) << cudaGetErrorString(e);
    if (dev < kMaxDevices) attr_set[dev].store(true, std::memory_order_release);
  }
  dim3 grid((M + kTQ - 1) / kTQ, (unsigned)num_splits);
  dsa_indexer_logits_ragged_kernel<<<grid, kThreads, kSmemBytes, stream>>>(p, (int)num_splits);
  cudaError_t e = cudaGetLastError();
  TVM_FFI_ICHECK(e == cudaSuccess)
      << "dsa_indexer_logits_sm80_ragged launch: " << cudaGetErrorString(e);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsa_indexer_logits_sm80_ragged, dsa_indexer_logits_sm80_ragged);
