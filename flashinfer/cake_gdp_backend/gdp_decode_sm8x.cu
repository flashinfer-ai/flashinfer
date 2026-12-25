/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Gated DeltaProduct decode / MTP verification for compute capability 8.x
// (SM80 / SM86 / SM89).
//
// One launch runs the gates, the Householder sub-steps, the readout and the
// state writeback of up to T tokens, so a layer's decode step reads and writes
// each state slot once.
//
// Grid (64 / kRowsPerBlock, H, B).  A warp owns kRowsPerWarp rows of one
// state matrix [V = 64, K = 128]; a lane owns 4 of the 128 K elements, so the
// rows stay in registers for the whole call and every reduction is within one
// warp.  The token inputs (k, q, v, the gates) are first staged in shared
// memory with many loads in flight, so the token recurrence, which is one
// dependent chain, never waits for a global load.
//
// Semantics per token t of batch row b, head h:
//   g = max(-exp(A_log) * softplus(a + dt_bias), lower_bound)  (threshold 20)
//   S = exp(g) * S
//   for j in 0..n-1:  S += sigmoid(b_j) * (v_j - S k_j) k_j^T
//   out = scale * S q
// with q and k_j L2-normalized as x / sqrt(sum x^2 + 1e-6) when requested.
// A slot index outside [0, pool_size) selects nothing: a batch row whose read
// slot is such is skipped entirely, a write or snapshot slot is not stored.

#include <cuda_bf16.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace {

constexpr int kHeadDimK = 128;
constexpr int kHeadDimV = 64;
constexpr int kRowsPerWarp = 4;
constexpr int kWarpsPerBlock = 4;
constexpr int kRowsPerBlock = kRowsPerWarp * kWarpsPerBlock;
static_assert(kHeadDimK == 32 * 4, "a lane owns one float4 of K");
static_assert(kHeadDimV % kRowsPerBlock == 0, "rows must split evenly");
// Vectors a warp stages with their loads in flight together.
constexpr int kStageBatch = 4;
constexpr int kMaxTokens = 16;
constexpr int kMaxHouseholder = 4;

// Shared memory of one block, in FP32, for T tokens and n sub-steps:
//   vectors [T * (n + 1)][K]        k of the sub-steps, then q, per token
//   gates   [T * (n + 1)]           beta of the sub-steps, then alpha, per token
//   values  [T * n][kRowsPerBlock]  v of the block's rows
constexpr int shared_floats(int num_tokens, int householder) {
  const int vectors = num_tokens * (householder + 1);
  return vectors * kHeadDimK + vectors + num_tokens * householder * kRowsPerBlock;
}
// Within the 48 KiB a block gets without opting in.
static_assert(shared_floats(kMaxTokens, kMaxHouseholder) * sizeof(float) <= 48 * 1024,
              "shared memory budget");

struct Params {
  const __nv_bfloat16* q;      // [B, T, H, K]
  const __nv_bfloat16* k;      // [B, T, n, H, K]
  const __nv_bfloat16* v;      // [B, T, n, H, V]
  const __nv_bfloat16* a;      // [B, T, H]
  const __nv_bfloat16* b;      // [B, T, n, H]
  __nv_bfloat16* out;          // [B, T, H, V]
  float* state;                // [pool_size, H, V, K]
  const float* A_log;          // [H]
  const float* dt_bias;        // [H]
  const int32_t* read_slots;   // [B]
  const int32_t* write_slots;  // [B]
  const int32_t* ssm_slots;    // [B, T], read only when use_ssm
  int64_t q_stride[3];
  int64_t k_stride[4];
  int64_t v_stride[4];  // the innermost stride of v is 1
  int64_t a_stride[3];
  int64_t b_stride[4];
  int64_t out_stride[3];  // the innermost stride of out is 1
  int64_t state_stride[3];
  float scale;
  float lower_bound;
  uint32_t pool_size;
  int num_tokens;
  bool write_state;
  bool use_ssm;
};

__device__ __forceinline__ float softplus_threshold20(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

// Four adjacent BF16 values (8-byte aligned) widened to FP32.  A BF16 value is
// the upper half of the FP32 value it stands for.
__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* ptr) {
  const uint2 bits = *reinterpret_cast<const uint2*>(ptr);
  return make_float4(__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xffff0000u),
                     __uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xffff0000u));
}

__device__ __forceinline__ float dot4(const float4& x, const float4& y) {
  return x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
}

// Sums N independent values over the warp; every lane receives the results.
// The N shuffles of one step are independent, which hides their latency.
template <int N>
__device__ __forceinline__ void warp_sum(float (&x)[N]) {
  for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      x[i] += __shfl_xor_sync(0xffffffffu, x[i], offset);
    }
  }
}

__device__ __forceinline__ void store_state(float* rows, int64_t row_stride,
                                            const float4 (&s)[kRowsPerWarp]) {
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    *reinterpret_cast<float4*>(rows + r * row_stride) = s[r];
  }
}

template <int kHouseholder, bool kL2Norm>
__global__ void __launch_bounds__(32 * kWarpsPerBlock) gdp_decode_sm8x_kernel(const Params p) {
  const int lane = threadIdx.x & 31;
  const int row0 = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5) * kRowsPerWarp;
  const int h = blockIdx.y;
  const int64_t batch = blockIdx.z;

  const uint32_t read = static_cast<uint32_t>(p.read_slots[batch]);
  if (read >= p.pool_size) return;

  const int64_t head_rows = h * p.state_stride[1] + row0 * p.state_stride[2] + lane * 4;
  const int64_t row_stride = p.state_stride[2];
  float4 s[kRowsPerWarp];
  {
    const float* rows = p.state + read * p.state_stride[0] + head_rows;
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s[r] = *reinterpret_cast<const float4*>(rows + r * row_stride);
    }
  }

  // Stage the token inputs.  The state loads above are already in flight.
  extern __shared__ float shared[];
  const int num_vectors = p.num_tokens * (kHouseholder + 1);
  float4* vectors = reinterpret_cast<float4*>(shared);
  float* gates = shared + num_vectors * kHeadDimK;
  float* values = gates + num_vectors;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int block_row0 = blockIdx.x * kRowsPerBlock;
  // k and q: warp w owns the vectors w, w + kWarpsPerBlock, ...
  for (int base = warp; base < num_vectors; base += kWarpsPerBlock * kStageBatch) {
    float4 x[kStageBatch];
#pragma unroll
    for (int i = 0; i < kStageBatch; ++i) {
      const int m = base + i * kWarpsPerBlock;
      if (m >= num_vectors) {
        x[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        continue;
      }
      const int t = m / (kHouseholder + 1);
      const int j = m % (kHouseholder + 1);
      const __nv_bfloat16* src =
          j < kHouseholder ? p.k + batch * p.k_stride[0] + t * p.k_stride[1] + j * p.k_stride[2] +
                                 h * p.k_stride[3]
                           : p.q + batch * p.q_stride[0] + t * p.q_stride[1] + h * p.q_stride[2];
      x[i] = load_bf16x4(src + lane * 4);
    }
    if (kL2Norm) {
      float sum[kStageBatch];
#pragma unroll
      for (int i = 0; i < kStageBatch; ++i) sum[i] = dot4(x[i], x[i]);
      warp_sum(sum);
#pragma unroll
      for (int i = 0; i < kStageBatch; ++i) {
        const float inv = rsqrtf(sum[i] + 1e-6f);
        x[i].x *= inv;
        x[i].y *= inv;
        x[i].z *= inv;
        x[i].w *= inv;
      }
    }
#pragma unroll
    for (int i = 0; i < kStageBatch; ++i) {
      const int m = base + i * kWarpsPerBlock;
      if (m < num_vectors) vectors[m * 32 + lane] = x[i];
    }
  }
  // v of the block's rows.
  for (int i = tid; i < p.num_tokens * kHouseholder * kRowsPerBlock; i += 32 * kWarpsPerBlock) {
    const int step = i / kRowsPerBlock;
    values[i] = __bfloat162float(p.v[batch * p.v_stride[0] + (step / kHouseholder) * p.v_stride[1] +
                                     (step % kHouseholder) * p.v_stride[2] + h * p.v_stride[3] +
                                     block_row0 + i % kRowsPerBlock]);
  }
  // Gates: num_vectors <= 80, one per thread.
  if (tid < num_vectors) {
    const int t = tid / (kHouseholder + 1);
    const int j = tid % (kHouseholder + 1);
    if (j < kHouseholder) {
      const float logit = __bfloat162float(
          p.b[batch * p.b_stride[0] + t * p.b_stride[1] + j * p.b_stride[2] + h * p.b_stride[3]]);
      gates[tid] = 1.0f / (1.0f + expf(-logit));
    } else {
      const float a =
          __bfloat162float(p.a[batch * p.a_stride[0] + t * p.a_stride[1] + h * p.a_stride[2]]);
      float log_decay = -expf(p.A_log[h]) * softplus_threshold20(a + p.dt_bias[h]);
      if (log_decay < p.lower_bound) log_decay = p.lower_bound;  // a NaN stays NaN
      gates[tid] = expf(log_decay);
    }
  }
  __syncthreads();

  for (int t = 0; t < p.num_tokens; ++t) {
    const int m0 = t * (kHouseholder + 1);
    const float alpha = gates[m0 + kHouseholder];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      s[r].x *= alpha;
      s[r].y *= alpha;
      s[r].z *= alpha;
      s[r].w *= alpha;
    }

#pragma unroll
    for (int j = 0; j < kHouseholder; ++j) {
      const float4 k = vectors[(m0 + j) * 32 + lane];
      const float beta = gates[m0 + j];
      const float* v = values + (t * kHouseholder + j) * kRowsPerBlock + warp * kRowsPerWarp;
      float u[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) u[r] = dot4(s[r], k);
      warp_sum(u);
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const float c = beta * (v[r] - u[r]);
        s[r].x += c * k.x;
        s[r].y += c * k.y;
        s[r].z += c * k.z;
        s[r].w += c * k.w;
      }
    }

    const float4 q = vectors[(m0 + kHouseholder) * 32 + lane];
    float o[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) o[r] = dot4(s[r], q);
    warp_sum(o);
    // Every lane holds every row's sum; lane r stores row r.
    if (lane < kRowsPerWarp) {
      float value = o[0];
#pragma unroll
      for (int r = 1; r < kRowsPerWarp; ++r) value = lane == r ? o[r] : value;
      p.out[batch * p.out_stride[0] + t * p.out_stride[1] + h * p.out_stride[2] + row0 + lane] =
          __float2bfloat16(p.scale * value);
    }

    if (p.use_ssm) {
      const uint32_t slot = static_cast<uint32_t>(p.ssm_slots[batch * p.num_tokens + t]);
      if (slot < p.pool_size) {
        store_state(p.state + slot * p.state_stride[0] + head_rows, row_stride, s);
      }
    }
  }

  if (p.write_state) {
    const uint32_t slot = static_cast<uint32_t>(p.write_slots[batch]);
    if (slot < p.pool_size) {
      store_state(p.state + slot * p.state_stride[0] + head_rows, row_stride, s);
    }
  }
}

template <bool kL2Norm>
void launch(const Params& p, int householder, dim3 grid, cudaStream_t stream) {
  const int threads = 32 * kWarpsPerBlock;
  const size_t shared = shared_floats(p.num_tokens, householder) * sizeof(float);
  switch (householder) {
    case 1:
      gdp_decode_sm8x_kernel<1, kL2Norm><<<grid, threads, shared, stream>>>(p);
      break;
    case 2:
      gdp_decode_sm8x_kernel<2, kL2Norm><<<grid, threads, shared, stream>>>(p);
      break;
    case 3:
      gdp_decode_sm8x_kernel<3, kL2Norm><<<grid, threads, shared, stream>>>(p);
      break;
    case 4:
      gdp_decode_sm8x_kernel<4, kL2Norm><<<grid, threads, shared, stream>>>(p);
      break;
    default:
      TVM_FFI_ICHECK(false) << "num_householder must be 1 to 4, got " << householder;
  }
}

template <int N>
void copy_strides(const TensorView& x, int64_t (&strides)[N]) {
  for (int i = 0; i < N; ++i) strides[i] = x.stride(i);
}

}  // namespace

// The caller (flashinfer.cake_gdp_backend) validates dtypes, shapes, devices,
// inner strides and alignment; the checks here cover only the sizes the
// kernel's indexing assumes.
void gdp_decode_sm8x(TensorView q, TensorView k, TensorView v, TensorView state, TensorView A_log,
                     TensorView a, TensorView dt_bias, TensorView b, TensorView out,
                     TensorView read_slots, TensorView write_slots, TensorView ssm_slots,
                     double scale, double lower_bound, int64_t disable_state_update,
                     int64_t use_ssm, int64_t use_l2norm) {
  CHECK_INPUT_TYPE(q, dl_bfloat16);
  CHECK_INPUT_TYPE(k, dl_bfloat16);
  CHECK_INPUT_TYPE(v, dl_bfloat16);
  CHECK_INPUT_TYPE(a, dl_bfloat16);
  CHECK_INPUT_TYPE(b, dl_bfloat16);
  CHECK_INPUT_TYPE(out, dl_bfloat16);
  CHECK_INPUT_TYPE(state, dl_float32);
  CHECK_INPUT_TYPE(A_log, dl_float32);
  CHECK_INPUT_TYPE(dt_bias, dl_float32);
  CHECK_INPUT_TYPE(read_slots, dl_int32);
  CHECK_INPUT_TYPE(write_slots, dl_int32);
  CHECK_INPUT_TYPE(ssm_slots, dl_int32);
  CHECK_DIM(4, q);
  CHECK_DIM(5, k);
  CHECK_DIM(5, v);
  CHECK_DIM(3, a);
  CHECK_DIM(4, b);
  CHECK_DIM(4, out);
  CHECK_DIM(4, state);

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t householder = k.size(2);
  TVM_FFI_ICHECK_LE(T, kMaxTokens);
  TVM_FFI_ICHECK_LE(householder, kMaxHouseholder);
  TVM_FFI_ICHECK_EQ(q.size(3), kHeadDimK);
  TVM_FFI_ICHECK_EQ(k.size(4), kHeadDimK);
  TVM_FFI_ICHECK_EQ(v.size(4), kHeadDimV);
  TVM_FFI_ICHECK_EQ(out.size(3), kHeadDimV);
  TVM_FFI_ICHECK_EQ(state.size(1), H);
  TVM_FFI_ICHECK_EQ(state.size(2), kHeadDimV);
  TVM_FFI_ICHECK_EQ(state.size(3), kHeadDimK);
  TVM_FFI_ICHECK_EQ(state.stride(3), 1);
  TVM_FFI_ICHECK_EQ(A_log.size(0), H);
  TVM_FFI_ICHECK_EQ(dt_bias.size(0), H);
  TVM_FFI_ICHECK_EQ(read_slots.size(0), B);
  TVM_FFI_ICHECK_EQ(write_slots.size(0), B);
  TVM_FFI_ICHECK_EQ(ssm_slots.size(0), B);
  TVM_FFI_ICHECK_EQ(ssm_slots.size(1), T);

  Params p;
  p.q = static_cast<const __nv_bfloat16*>(q.data_ptr());
  p.k = static_cast<const __nv_bfloat16*>(k.data_ptr());
  p.v = static_cast<const __nv_bfloat16*>(v.data_ptr());
  p.a = static_cast<const __nv_bfloat16*>(a.data_ptr());
  p.b = static_cast<const __nv_bfloat16*>(b.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.state = static_cast<float*>(state.data_ptr());
  p.A_log = static_cast<const float*>(A_log.data_ptr());
  p.dt_bias = static_cast<const float*>(dt_bias.data_ptr());
  p.read_slots = static_cast<const int32_t*>(read_slots.data_ptr());
  p.write_slots = static_cast<const int32_t*>(write_slots.data_ptr());
  p.ssm_slots = static_cast<const int32_t*>(ssm_slots.data_ptr());
  copy_strides(q, p.q_stride);
  copy_strides(k, p.k_stride);
  copy_strides(v, p.v_stride);
  copy_strides(a, p.a_stride);
  copy_strides(b, p.b_stride);
  copy_strides(out, p.out_stride);
  copy_strides(state, p.state_stride);
  p.scale = static_cast<float>(scale);
  p.lower_bound = static_cast<float>(lower_bound);
  p.pool_size = static_cast<uint32_t>(state.size(0));
  p.num_tokens = static_cast<int>(T);
  p.use_ssm = use_ssm != 0;
  p.write_state = !p.use_ssm && disable_state_update == 0;

  const dim3 grid(kHeadDimV / kRowsPerBlock, static_cast<unsigned>(H), static_cast<unsigned>(B));
  tvm::ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaStream_t stream = get_stream(q.device());
  if (use_l2norm != 0) {
    launch<true>(p, static_cast<int>(householder), grid, stream);
  } else {
    launch<false>(p, static_cast<int>(householder), grid, stream);
  }
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "gdp_decode_sm8x launch failed: " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gdp_decode_sm8x, gdp_decode_sm8x);
