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

typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
#if defined(__CUDACC_RTC__) || defined(_MSC_VER)
typedef unsigned long long uint64_t;
#else
typedef unsigned long      uint64_t;
#endif
static_assert(sizeof(uint64_t) == 8, "Cake requires an LP64 CUDA host ABI");
typedef signed int         int32_t;
typedef short int          int16_t;
struct __align__(64) CakeTensorMap64 { uint64_t opaque[16]; };
static_assert(sizeof(CakeTensorMap64) == 128, "64-aligned tensor-map ABI size");
static_assert(alignof(CakeTensorMap64) == 64, "64-aligned tensor-map ABI alignment");
struct CakeFastDivmod { int32_t divisor; uint32_t multiplier; uint32_t shift_right; };
static_assert(sizeof(CakeFastDivmod) == 12, "CakeFastDivmod CUDA ABI must be 12 bytes");
static_assert(alignof(CakeFastDivmod) == 4, "CakeFastDivmod CUDA ABI must be 4-byte aligned");

#if defined(__CUDACC_RTC__)
typedef struct __align__(128) { uint64_t opaque[16]; } CUtensorMap;
#else
#include <cuda.h>
#endif

static_assert(sizeof(CUtensorMap) == 128, "CUtensorMap CUDA ABI must be 128 bytes");
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ int make_warp_uniform(int x) {
    int result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1F, 0xFFFFFFFF;"
                 : "=r"(result) : "r"(x));
    return result;
}

#define LAUNCH_MIN_BLOCKS 4

#include <math_constants.h>

__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


#if __CUDA_ARCH__ == 900
__device__ __forceinline__ float mul_f32_rn_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
#else
__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 fma_f32x2_rn_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
#endif
    return r;
}

extern "C" {

__global__ __launch_bounds__(64, LAUNCH_MIN_BLOCKS) void
kernel_cake_gdp_78fc9caafee16e2af047(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, float* __restrict__ state, float* __restrict__ A_log, __nv_bfloat16* __restrict__ a, float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int* __restrict__ initial_state_indices, int* __restrict__ output_state_indices, int* __restrict__ ssm_state_indices, CakeFastDivmod heads, int num_tokens, float scale, float lower_bound, int disable_state_update, int use_ssm_state_indices, long long state_size_p0, long long state_stride_p1, long long state_stride_p2, long long state_stride_p0, long long k_stride_p0, long long k_stride_p1, long long k_stride_p2, long long v_stride_p0, long long v_stride_p1, long long v_stride_p2, long long b_stride_p0, long long b_stride_p1, long long b_stride_p2, long long q_stride_p0, long long q_stride_p1, long long q_stride_p2, long long a_stride_p0, long long a_stride_p1, long long a_stride_p2, long long ssm_state_indices_stride_p0, long long ssm_state_indices_stride_p1, long long out_stride_p0, long long out_stride_p1, long long out_stride_p2)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
#if __CUDA_ARCH__ == 900
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#else
#if __CUDA_ARCH__ == 1000
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);
#else
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif
#endif

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    float* sK = reinterpret_cast<float*>(smem_raw + 0);
    const int sK_addr = smem + 0;
    float* sQ = reinterpret_cast<float*>(smem_raw + 8192);
    const int sQ_addr = smem + 8192;
    float* sV = reinterpret_cast<float*>(smem_raw + 16384);
    const int sV_addr = smem + 16384;
    float* sAlpha = reinterpret_cast<float*>(smem_raw + 20480);
    const int sAlpha_addr = smem + 20480;
    float* sBeta = reinterpret_cast<float*>(smem_raw + 20544);
    const int sBeta_addr = smem + 20544;
    int* sSsm = reinterpret_cast<int*>(smem_raw + 20608);
    const int sSsm_addr = smem + 20608;

    // === Task calls (declaration order) ===
    uint32_t _fast_div_q_0 = (heads.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)blockIdx.x), heads.multiplier) >> heads.shift_right) : (uint32_t)((unsigned int)blockIdx.x);
    uint32_t _fast_div_r_0 = (uint32_t)((unsigned int)blockIdx.x) - _fast_div_q_0 * (uint32_t)(heads.divisor);
    int n = (int)_fast_div_q_0;
    int h = (int)_fast_div_r_0;
    int tid_0 = tid;
    int lane_local = lane;
    int warp_local = warp;
    int q_warp_local = warp_local;
    int u = tid_0 - tid_0 / 4 * 4;
    int g = tid_0 / 4;
    int row0 = g * 4;
    unsigned int lane_byte = (unsigned int)(u * 16);
    unsigned int group_byte = (unsigned int)(g * 16);
    long long lane_elem = (long long)(u * 4);
    long long state_pool_size = state_size_p0;
    int read_state_slot_raw = initial_state_indices[n];
    int read_state_slot_valid = ((read_state_slot_raw >= 0 && state_pool_size > (long long)read_state_slot_raw) ? 1 : 0);
    int write_state_slot_raw = output_state_indices[n];
    int write_state_slot_valid = ((write_state_slot_raw >= 0 && state_pool_size > (long long)write_state_slot_raw) ? 1 : 0);
    long long head_rows_off = (long long)h * state_stride_p1 + (long long)row0 * state_stride_p2 + lane_elem;
    long long read_rows_base = (long long)read_state_slot_raw * state_stride_p0 + head_rows_off;
    long long write_rows_base = (long long)write_state_slot_raw * state_stride_p0 + head_rows_off;
    int k_col0 = lane_local * 4;
    int steps = num_tokens;
    alignas(8) float r_q[4];
    alignas(8) float r_k[4];
    if (read_state_slot_valid != 0) {
        alignas(8) float S[128];
#if __CUDA_ARCH__ == 900
#else
        float2 S2[64];
#endif
        alignas(8) float k_regs[32];
#if __CUDA_ARCH__ == 900
#else
        float2 k2[16];
#endif
        alignas(8) float v_regs[4];
        alignas(8) float o4[4];
        alignas(8) float r_h[4];
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base);
            S[0 + 0] = _v4.x;
            S[0 + 1] = _v4.y;
            S[0 + 2] = _v4.z;
            S[0 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 16ll);
            S[4 + 0] = _v4.x;
            S[4 + 1] = _v4.y;
            S[4 + 2] = _v4.z;
            S[4 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 32ll);
            S[8 + 0] = _v4.x;
            S[8 + 1] = _v4.y;
            S[8 + 2] = _v4.z;
            S[8 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 48ll);
            S[12 + 0] = _v4.x;
            S[12 + 1] = _v4.y;
            S[12 + 2] = _v4.z;
            S[12 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 64ll);
            S[16 + 0] = _v4.x;
            S[16 + 1] = _v4.y;
            S[16 + 2] = _v4.z;
            S[16 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 80ll);
            S[20 + 0] = _v4.x;
            S[20 + 1] = _v4.y;
            S[20 + 2] = _v4.z;
            S[20 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 96ll);
            S[24 + 0] = _v4.x;
            S[24 + 1] = _v4.y;
            S[24 + 2] = _v4.z;
            S[24 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 112ll);
            S[28 + 0] = _v4.x;
            S[28 + 1] = _v4.y;
            S[28 + 2] = _v4.z;
            S[28 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2);
            S[32 + 0] = _v4.x;
            S[32 + 1] = _v4.y;
            S[32 + 2] = _v4.z;
            S[32 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 16ll);
            S[36 + 0] = _v4.x;
            S[36 + 1] = _v4.y;
            S[36 + 2] = _v4.z;
            S[36 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 32ll);
            S[40 + 0] = _v4.x;
            S[40 + 1] = _v4.y;
            S[40 + 2] = _v4.z;
            S[40 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 48ll);
            S[44 + 0] = _v4.x;
            S[44 + 1] = _v4.y;
            S[44 + 2] = _v4.z;
            S[44 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 64ll);
            S[48 + 0] = _v4.x;
            S[48 + 1] = _v4.y;
            S[48 + 2] = _v4.z;
            S[48 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 80ll);
            S[52 + 0] = _v4.x;
            S[52 + 1] = _v4.y;
            S[52 + 2] = _v4.z;
            S[52 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 96ll);
            S[56 + 0] = _v4.x;
            S[56 + 1] = _v4.y;
            S[56 + 2] = _v4.z;
            S[56 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + state_stride_p2 + 112ll);
            S[60 + 0] = _v4.x;
            S[60 + 1] = _v4.y;
            S[60 + 2] = _v4.z;
            S[60 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2);
            S[64 + 0] = _v4.x;
            S[64 + 1] = _v4.y;
            S[64 + 2] = _v4.z;
            S[64 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 16ll);
            S[68 + 0] = _v4.x;
            S[68 + 1] = _v4.y;
            S[68 + 2] = _v4.z;
            S[68 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 32ll);
            S[72 + 0] = _v4.x;
            S[72 + 1] = _v4.y;
            S[72 + 2] = _v4.z;
            S[72 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 48ll);
            S[76 + 0] = _v4.x;
            S[76 + 1] = _v4.y;
            S[76 + 2] = _v4.z;
            S[76 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 64ll);
            S[80 + 0] = _v4.x;
            S[80 + 1] = _v4.y;
            S[80 + 2] = _v4.z;
            S[80 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 80ll);
            S[84 + 0] = _v4.x;
            S[84 + 1] = _v4.y;
            S[84 + 2] = _v4.z;
            S[84 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 96ll);
            S[88 + 0] = _v4.x;
            S[88 + 1] = _v4.y;
            S[88 + 2] = _v4.z;
            S[88 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 2ll * state_stride_p2 + 112ll);
            S[92 + 0] = _v4.x;
            S[92 + 1] = _v4.y;
            S[92 + 2] = _v4.z;
            S[92 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2);
            S[96 + 0] = _v4.x;
            S[96 + 1] = _v4.y;
            S[96 + 2] = _v4.z;
            S[96 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 16ll);
            S[100 + 0] = _v4.x;
            S[100 + 1] = _v4.y;
            S[100 + 2] = _v4.z;
            S[100 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 32ll);
            S[104 + 0] = _v4.x;
            S[104 + 1] = _v4.y;
            S[104 + 2] = _v4.z;
            S[104 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 48ll);
            S[108 + 0] = _v4.x;
            S[108 + 1] = _v4.y;
            S[108 + 2] = _v4.z;
            S[108 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 64ll);
            S[112 + 0] = _v4.x;
            S[112 + 1] = _v4.y;
            S[112 + 2] = _v4.z;
            S[112 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 80ll);
            S[116 + 0] = _v4.x;
            S[116 + 1] = _v4.y;
            S[116 + 2] = _v4.z;
            S[116 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 96ll);
            S[120 + 0] = _v4.x;
            S[120 + 1] = _v4.y;
            S[120 + 2] = _v4.z;
            S[120 + 3] = _v4.w;
        }
        {
            float4 _v4 = *reinterpret_cast<const float4*>(state + read_rows_base + 3ll * state_stride_p2 + 112ll);
            S[124 + 0] = _v4.x;
            S[124 + 1] = _v4.y;
            S[124 + 2] = _v4.z;
            S[124 + 3] = _v4.w;
        }
        #pragma unroll 2
        for (int mm = 0; mm < 8; mm++) {
            int m = mm * 2 + warp_local;
            if (m < steps) {
                long long k_index = (long long)n * k_stride_p0 + (long long)m * k_stride_p1 + (long long)h * k_stride_p2;
                {
                    uint2 _vld_32;
                    _vld_32 = *reinterpret_cast<const uint2*>(k + k_index + (long long)k_col0);
                    uint32_t* _vpairs_32 = reinterpret_cast<uint32_t*>(&_vld_32);
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
                        (&r_k[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_32[_pair]) << 16);
                        (&r_k[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_32[_pair]) & 0xffff0000u);
                    }
                }
#if __CUDA_ARCH__ == 900
                float x0_x = r_k[0];
                float x0_y = r_k[1];
                float x1_x = r_k[2];
                float x1_y = r_k[3];
                float sum_x;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_x) : "f"(x0_x), "f"(x0_x), "f"(0.0f));
                float sum_y;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_y) : "f"(x0_y), "f"(x0_y), "f"(0.0f));
                float _fma_33;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_33) : "f"(x1_x), "f"(x1_x), "f"(sum_x));
                sum_x = _fma_33;
                float _fma_34;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_34) : "f"(x1_y), "f"(x1_y), "f"(sum_y));
                sum_y = _fma_34;
                sum_x = sum_x + sum_y;
                float _warp_reduce_35 = sum_x;
#else
                float2 x0 = make_float2(r_k[0], r_k[1]);
                float2 x1 = make_float2(r_k[2], r_k[3]);
                float2 sum_pair = fma_f32x2_rn_ftz(x0, x0, make_float2(0.0f, 0.0f));
                sum_pair = fma_f32x2_rn_ftz(x1, x1, sum_pair);
                float sum_x = sum_pair.x + sum_pair.y;
                float _warp_reduce_33 = sum_x;
#endif
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
#if __CUDA_ARCH__ == 900
                    _warp_reduce_35 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_35, offset);
                float norm = rsqrtf(_warp_reduce_35 + 1e-06f);
                x0_x = mul_f32_rn_ftz(x0_x, norm);
                x0_y = mul_f32_rn_ftz(x0_y, norm);
                x1_x = mul_f32_rn_ftz(x1_x, norm);
                x1_y = mul_f32_rn_ftz(x1_y, norm);
                sK[m * 128 + k_col0] = x0_x;
                sK[m * 128 + k_col0 + 1] = x0_y;
                sK[m * 128 + k_col0 + 2] = x1_x;
                sK[m * 128 + k_col0 + 3] = x1_y;
#else
                    _warp_reduce_33 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_33, offset);
                float norm = rsqrtf(_warp_reduce_33 + 1e-06f);
                float2 norm2 = make_float2(norm, norm);
                x0 = mul_f32x2(x0, norm2);
                x1 = mul_f32x2(x1, norm2);
                sK[m * 128 + k_col0] = x0.x;
                sK[m * 128 + k_col0 + 1] = x0.y;
                sK[m * 128 + k_col0 + 2] = x1.x;
                sK[m * 128 + k_col0 + 3] = x1.y;
#endif
                long long v_index = (long long)n * v_stride_p0 + (long long)m * v_stride_p1 + (long long)h * v_stride_p2;
                int v_col = lane_local * 2;
                sV[m * 64 + v_col] = (float)v[v_index + (long long)v_col];
                sV[m * 64 + v_col + 1] = (float)v[v_index + (long long)v_col + 1ll];
                if (lane_local == 0) {
                    long long b_index = (long long)n * b_stride_p0 + (long long)m * b_stride_p1 + (long long)h * b_stride_p2;
#if __CUDA_ARCH__ == 900
                    float _exp_37 = __expf(-(float)b[b_index]);
                    float _rcp_36 = approx_rcp(1.0f + _exp_37);
                    sBeta[m] = _rcp_36;
#else
                    float _exp_35 = __expf(-(float)b[b_index]);
                    float _rcp_34 = approx_rcp(1.0f + _exp_35);
                    sBeta[m] = _rcp_34;
#endif
                }
            }
        }
        #pragma unroll 2
        for (int tt = 0; tt < 8; tt++) {
            int t = tt * 2 + warp_local;
            if (t < num_tokens) {
                long long q_index = (long long)n * q_stride_p0 + (long long)t * q_stride_p1 + (long long)h * q_stride_p2;
                {
#if __CUDA_ARCH__ == 900
                    uint2 _vld_38;
                    _vld_38 = *reinterpret_cast<const uint2*>(q + q_index + (long long)k_col0);
                    uint32_t* _vpairs_38 = reinterpret_cast<uint32_t*>(&_vld_38);
#else
                    uint2 _vld_36;
                    _vld_36 = *reinterpret_cast<const uint2*>(q + q_index + (long long)k_col0);
                    uint32_t* _vpairs_36 = reinterpret_cast<uint32_t*>(&_vld_36);
#endif
                    #pragma unroll
                    for (int _pair = 0; _pair < 2; _pair++) {
#if __CUDA_ARCH__ == 900
                        (&r_q[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_38[_pair]) << 16);
                        (&r_q[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_38[_pair]) & 0xffff0000u);
#else
                        (&r_q[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_36[_pair]) << 16);
                        (&r_q[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_36[_pair]) & 0xffff0000u);
#endif
                    }
                }
#if __CUDA_ARCH__ == 900
                float x0_x_1 = r_q[0];
                float x0_y_1 = r_q[1];
                float x1_x_1 = r_q[2];
                float x1_y_1 = r_q[3];
                float sum_x_1;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_x_1) : "f"(x0_x_1), "f"(x0_x_1), "f"(0.0f));
                float sum_y_1;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_y_1) : "f"(x0_y_1), "f"(x0_y_1), "f"(0.0f));
                float _fma_39;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_39) : "f"(x1_x_1), "f"(x1_x_1), "f"(sum_x_1));
                sum_x_1 = _fma_39;
                float _fma_40;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_40) : "f"(x1_y_1), "f"(x1_y_1), "f"(sum_y_1));
                sum_y_1 = _fma_40;
                sum_x_1 = sum_x_1 + sum_y_1;
                float _warp_reduce_41 = sum_x_1;
#else
                float2 x0_1 = make_float2(r_q[0], r_q[1]);
                float2 x1_1 = make_float2(r_q[2], r_q[3]);
                float2 sum_pair_1 = fma_f32x2_rn_ftz(x0_1, x0_1, make_float2(0.0f, 0.0f));
                sum_pair_1 = fma_f32x2_rn_ftz(x1_1, x1_1, sum_pair_1);
                float sum_x_1 = sum_pair_1.x + sum_pair_1.y;
                float _warp_reduce_37 = sum_x_1;
#endif
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
#if __CUDA_ARCH__ == 900
                    _warp_reduce_41 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_41, offset);
                float norm_1 = rsqrtf(_warp_reduce_41 + 1e-06f);
#else
                    _warp_reduce_37 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_37, offset);
                float norm_1 = rsqrtf(_warp_reduce_37 + 1e-06f);
#endif
                norm_1 = norm_1 * scale;
#if __CUDA_ARCH__ == 900
                x0_x_1 = mul_f32_rn_ftz(x0_x_1, norm_1);
                x0_y_1 = mul_f32_rn_ftz(x0_y_1, norm_1);
                x1_x_1 = mul_f32_rn_ftz(x1_x_1, norm_1);
                x1_y_1 = mul_f32_rn_ftz(x1_y_1, norm_1);
                sQ[t * 128 + k_col0] = x0_x_1;
                sQ[t * 128 + k_col0 + 1] = x0_y_1;
                sQ[t * 128 + k_col0 + 2] = x1_x_1;
                sQ[t * 128 + k_col0 + 3] = x1_y_1;
#else
                float2 norm2_1 = make_float2(norm_1, norm_1);
                x0_1 = mul_f32x2(x0_1, norm2_1);
                x1_1 = mul_f32x2(x1_1, norm2_1);
                sQ[t * 128 + k_col0] = x0_1.x;
                sQ[t * 128 + k_col0 + 1] = x0_1.y;
                sQ[t * 128 + k_col0 + 2] = x1_1.x;
                sQ[t * 128 + k_col0 + 3] = x1_1.y;
#endif
                if (lane_local == 0) {
                    long long gate_index = (long long)n * a_stride_p0 + (long long)t * a_stride_p1 + (long long)h * a_stride_p2;
                    float xv = (float)a[gate_index] + dt_bias[h];
                    float softplus_x = xv;
                    if (xv <= 20.0f) {
#if __CUDA_ARCH__ == 900
                        float _exp_43 = __expf(xv);
                        float _log2_42;
                        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_42) : "f"(1.0f + _exp_43));
                        softplus_x = _log2_42 * 0.6931472f;
#else
                        float _exp_39 = __expf(xv);
                        float _log2_38;
                        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_38) : "f"(1.0f + _exp_39));
                        softplus_x = _log2_38 * 0.6931472f;
#endif
                    }
#if __CUDA_ARCH__ == 900
                    float _exp_44 = __expf(A_log[h]);
                    float g_log = -_exp_44 * softplus_x;
                    float _max_45;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_45) : "f"(g_log), "f"(lower_bound));
                    g_log = _max_45;
                    float _exp_46 = __expf(g_log);
                    sAlpha[t] = _exp_46;
#else
                    float _exp_40 = __expf(A_log[h]);
                    float g_log = -_exp_40 * softplus_x;
                    float _max_41;
                    asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_41) : "f"(g_log), "f"(lower_bound));
                    g_log = _max_41;
                    float _exp_42 = __expf(g_log);
                    sAlpha[t] = _exp_42;
#endif
                    if (use_ssm_state_indices != 0) {
                        sSsm[t] = ssm_state_indices[(long long)n * ssm_state_indices_stride_p0 + (long long)t * ssm_state_indices_stride_p1];
                    }
                    if (use_ssm_state_indices == 0) {
                        sSsm[t] = -1;
                    }
                }
            }
        }
        __syncthreads();
#if __CUDA_ARCH__ == 900
#else
        S2[0] = make_float2(S[0], S[1]);
        S2[1] = make_float2(S[2], S[3]);
        S2[2] = make_float2(S[4], S[5]);
        S2[3] = make_float2(S[6], S[7]);
        S2[4] = make_float2(S[8], S[9]);
        S2[5] = make_float2(S[10], S[11]);
        S2[6] = make_float2(S[12], S[13]);
        S2[7] = make_float2(S[14], S[15]);
        S2[8] = make_float2(S[16], S[17]);
        S2[9] = make_float2(S[18], S[19]);
        S2[10] = make_float2(S[20], S[21]);
        S2[11] = make_float2(S[22], S[23]);
        S2[12] = make_float2(S[24], S[25]);
        S2[13] = make_float2(S[26], S[27]);
        S2[14] = make_float2(S[28], S[29]);
        S2[15] = make_float2(S[30], S[31]);
        S2[16] = make_float2(S[32], S[33]);
        S2[17] = make_float2(S[34], S[35]);
        S2[18] = make_float2(S[36], S[37]);
        S2[19] = make_float2(S[38], S[39]);
        S2[20] = make_float2(S[40], S[41]);
        S2[21] = make_float2(S[42], S[43]);
        S2[22] = make_float2(S[44], S[45]);
        S2[23] = make_float2(S[46], S[47]);
        S2[24] = make_float2(S[48], S[49]);
        S2[25] = make_float2(S[50], S[51]);
        S2[26] = make_float2(S[52], S[53]);
        S2[27] = make_float2(S[54], S[55]);
        S2[28] = make_float2(S[56], S[57]);
        S2[29] = make_float2(S[58], S[59]);
        S2[30] = make_float2(S[60], S[61]);
        S2[31] = make_float2(S[62], S[63]);
        S2[32] = make_float2(S[64], S[65]);
        S2[33] = make_float2(S[66], S[67]);
        S2[34] = make_float2(S[68], S[69]);
        S2[35] = make_float2(S[70], S[71]);
        S2[36] = make_float2(S[72], S[73]);
        S2[37] = make_float2(S[74], S[75]);
        S2[38] = make_float2(S[76], S[77]);
        S2[39] = make_float2(S[78], S[79]);
        S2[40] = make_float2(S[80], S[81]);
        S2[41] = make_float2(S[82], S[83]);
        S2[42] = make_float2(S[84], S[85]);
        S2[43] = make_float2(S[86], S[87]);
        S2[44] = make_float2(S[88], S[89]);
        S2[45] = make_float2(S[90], S[91]);
        S2[46] = make_float2(S[92], S[93]);
        S2[47] = make_float2(S[94], S[95]);
        S2[48] = make_float2(S[96], S[97]);
        S2[49] = make_float2(S[98], S[99]);
        S2[50] = make_float2(S[100], S[101]);
        S2[51] = make_float2(S[102], S[103]);
        S2[52] = make_float2(S[104], S[105]);
        S2[53] = make_float2(S[106], S[107]);
        S2[54] = make_float2(S[108], S[109]);
        S2[55] = make_float2(S[110], S[111]);
        S2[56] = make_float2(S[112], S[113]);
        S2[57] = make_float2(S[114], S[115]);
        S2[58] = make_float2(S[116], S[117]);
        S2[59] = make_float2(S[118], S[119]);
        S2[60] = make_float2(S[120], S[121]);
        S2[61] = make_float2(S[122], S[123]);
        S2[62] = make_float2(S[124], S[125]);
        S2[63] = make_float2(S[126], S[127]);
#endif
        if (use_ssm_state_indices != 0) {
            #pragma unroll 1
            for (int t_1 = 0; t_1 < num_tokens; t_1++) {
                float alpha = sAlpha[t_1];
#if __CUDA_ARCH__ == 900
                S[0] = mul_f32_rn_ftz(S[0], alpha);
                S[1] = mul_f32_rn_ftz(S[1], alpha);
                S[2] = mul_f32_rn_ftz(S[2], alpha);
                S[3] = mul_f32_rn_ftz(S[3], alpha);
                S[4] = mul_f32_rn_ftz(S[4], alpha);
                S[5] = mul_f32_rn_ftz(S[5], alpha);
                S[6] = mul_f32_rn_ftz(S[6], alpha);
                S[7] = mul_f32_rn_ftz(S[7], alpha);
                S[8] = mul_f32_rn_ftz(S[8], alpha);
                S[9] = mul_f32_rn_ftz(S[9], alpha);
                S[10] = mul_f32_rn_ftz(S[10], alpha);
                S[11] = mul_f32_rn_ftz(S[11], alpha);
                S[12] = mul_f32_rn_ftz(S[12], alpha);
                S[13] = mul_f32_rn_ftz(S[13], alpha);
                S[14] = mul_f32_rn_ftz(S[14], alpha);
                S[15] = mul_f32_rn_ftz(S[15], alpha);
                S[16] = mul_f32_rn_ftz(S[16], alpha);
                S[17] = mul_f32_rn_ftz(S[17], alpha);
                S[18] = mul_f32_rn_ftz(S[18], alpha);
                S[19] = mul_f32_rn_ftz(S[19], alpha);
                S[20] = mul_f32_rn_ftz(S[20], alpha);
                S[21] = mul_f32_rn_ftz(S[21], alpha);
                S[22] = mul_f32_rn_ftz(S[22], alpha);
                S[23] = mul_f32_rn_ftz(S[23], alpha);
                S[24] = mul_f32_rn_ftz(S[24], alpha);
                S[25] = mul_f32_rn_ftz(S[25], alpha);
                S[26] = mul_f32_rn_ftz(S[26], alpha);
                S[27] = mul_f32_rn_ftz(S[27], alpha);
                S[28] = mul_f32_rn_ftz(S[28], alpha);
                S[29] = mul_f32_rn_ftz(S[29], alpha);
                S[30] = mul_f32_rn_ftz(S[30], alpha);
                S[31] = mul_f32_rn_ftz(S[31], alpha);
                S[32] = mul_f32_rn_ftz(S[32], alpha);
                S[33] = mul_f32_rn_ftz(S[33], alpha);
                S[34] = mul_f32_rn_ftz(S[34], alpha);
                S[35] = mul_f32_rn_ftz(S[35], alpha);
                S[36] = mul_f32_rn_ftz(S[36], alpha);
                S[37] = mul_f32_rn_ftz(S[37], alpha);
                S[38] = mul_f32_rn_ftz(S[38], alpha);
                S[39] = mul_f32_rn_ftz(S[39], alpha);
                S[40] = mul_f32_rn_ftz(S[40], alpha);
                S[41] = mul_f32_rn_ftz(S[41], alpha);
                S[42] = mul_f32_rn_ftz(S[42], alpha);
                S[43] = mul_f32_rn_ftz(S[43], alpha);
                S[44] = mul_f32_rn_ftz(S[44], alpha);
                S[45] = mul_f32_rn_ftz(S[45], alpha);
                S[46] = mul_f32_rn_ftz(S[46], alpha);
                S[47] = mul_f32_rn_ftz(S[47], alpha);
                S[48] = mul_f32_rn_ftz(S[48], alpha);
                S[49] = mul_f32_rn_ftz(S[49], alpha);
                S[50] = mul_f32_rn_ftz(S[50], alpha);
                S[51] = mul_f32_rn_ftz(S[51], alpha);
                S[52] = mul_f32_rn_ftz(S[52], alpha);
                S[53] = mul_f32_rn_ftz(S[53], alpha);
                S[54] = mul_f32_rn_ftz(S[54], alpha);
                S[55] = mul_f32_rn_ftz(S[55], alpha);
                S[56] = mul_f32_rn_ftz(S[56], alpha);
                S[57] = mul_f32_rn_ftz(S[57], alpha);
                S[58] = mul_f32_rn_ftz(S[58], alpha);
                S[59] = mul_f32_rn_ftz(S[59], alpha);
                S[60] = mul_f32_rn_ftz(S[60], alpha);
                S[61] = mul_f32_rn_ftz(S[61], alpha);
                S[62] = mul_f32_rn_ftz(S[62], alpha);
                S[63] = mul_f32_rn_ftz(S[63], alpha);
                S[64] = mul_f32_rn_ftz(S[64], alpha);
                S[65] = mul_f32_rn_ftz(S[65], alpha);
                S[66] = mul_f32_rn_ftz(S[66], alpha);
                S[67] = mul_f32_rn_ftz(S[67], alpha);
                S[68] = mul_f32_rn_ftz(S[68], alpha);
                S[69] = mul_f32_rn_ftz(S[69], alpha);
                S[70] = mul_f32_rn_ftz(S[70], alpha);
                S[71] = mul_f32_rn_ftz(S[71], alpha);
                S[72] = mul_f32_rn_ftz(S[72], alpha);
                S[73] = mul_f32_rn_ftz(S[73], alpha);
                S[74] = mul_f32_rn_ftz(S[74], alpha);
                S[75] = mul_f32_rn_ftz(S[75], alpha);
                S[76] = mul_f32_rn_ftz(S[76], alpha);
                S[77] = mul_f32_rn_ftz(S[77], alpha);
                S[78] = mul_f32_rn_ftz(S[78], alpha);
                S[79] = mul_f32_rn_ftz(S[79], alpha);
                S[80] = mul_f32_rn_ftz(S[80], alpha);
                S[81] = mul_f32_rn_ftz(S[81], alpha);
                S[82] = mul_f32_rn_ftz(S[82], alpha);
                S[83] = mul_f32_rn_ftz(S[83], alpha);
                S[84] = mul_f32_rn_ftz(S[84], alpha);
                S[85] = mul_f32_rn_ftz(S[85], alpha);
                S[86] = mul_f32_rn_ftz(S[86], alpha);
                S[87] = mul_f32_rn_ftz(S[87], alpha);
                S[88] = mul_f32_rn_ftz(S[88], alpha);
                S[89] = mul_f32_rn_ftz(S[89], alpha);
                S[90] = mul_f32_rn_ftz(S[90], alpha);
                S[91] = mul_f32_rn_ftz(S[91], alpha);
                S[92] = mul_f32_rn_ftz(S[92], alpha);
                S[93] = mul_f32_rn_ftz(S[93], alpha);
                S[94] = mul_f32_rn_ftz(S[94], alpha);
                S[95] = mul_f32_rn_ftz(S[95], alpha);
                S[96] = mul_f32_rn_ftz(S[96], alpha);
                S[97] = mul_f32_rn_ftz(S[97], alpha);
                S[98] = mul_f32_rn_ftz(S[98], alpha);
                S[99] = mul_f32_rn_ftz(S[99], alpha);
                S[100] = mul_f32_rn_ftz(S[100], alpha);
                S[101] = mul_f32_rn_ftz(S[101], alpha);
                S[102] = mul_f32_rn_ftz(S[102], alpha);
                S[103] = mul_f32_rn_ftz(S[103], alpha);
                S[104] = mul_f32_rn_ftz(S[104], alpha);
                S[105] = mul_f32_rn_ftz(S[105], alpha);
                S[106] = mul_f32_rn_ftz(S[106], alpha);
                S[107] = mul_f32_rn_ftz(S[107], alpha);
                S[108] = mul_f32_rn_ftz(S[108], alpha);
                S[109] = mul_f32_rn_ftz(S[109], alpha);
                S[110] = mul_f32_rn_ftz(S[110], alpha);
                S[111] = mul_f32_rn_ftz(S[111], alpha);
                S[112] = mul_f32_rn_ftz(S[112], alpha);
                S[113] = mul_f32_rn_ftz(S[113], alpha);
                S[114] = mul_f32_rn_ftz(S[114], alpha);
                S[115] = mul_f32_rn_ftz(S[115], alpha);
                S[116] = mul_f32_rn_ftz(S[116], alpha);
                S[117] = mul_f32_rn_ftz(S[117], alpha);
                S[118] = mul_f32_rn_ftz(S[118], alpha);
                S[119] = mul_f32_rn_ftz(S[119], alpha);
                S[120] = mul_f32_rn_ftz(S[120], alpha);
                S[121] = mul_f32_rn_ftz(S[121], alpha);
                S[122] = mul_f32_rn_ftz(S[122], alpha);
                S[123] = mul_f32_rn_ftz(S[123], alpha);
                S[124] = mul_f32_rn_ftz(S[124], alpha);
                S[125] = mul_f32_rn_ftz(S[125], alpha);
                S[126] = mul_f32_rn_ftz(S[126], alpha);
                S[127] = mul_f32_rn_ftz(S[127], alpha);
#else
                float2 alpha2 = make_float2(alpha, alpha);
                S2[0] = mul_f32x2(S2[0], alpha2);
                S2[1] = mul_f32x2(S2[1], alpha2);
                S2[2] = mul_f32x2(S2[2], alpha2);
                S2[3] = mul_f32x2(S2[3], alpha2);
                S2[4] = mul_f32x2(S2[4], alpha2);
                S2[5] = mul_f32x2(S2[5], alpha2);
                S2[6] = mul_f32x2(S2[6], alpha2);
                S2[7] = mul_f32x2(S2[7], alpha2);
                S2[8] = mul_f32x2(S2[8], alpha2);
                S2[9] = mul_f32x2(S2[9], alpha2);
                S2[10] = mul_f32x2(S2[10], alpha2);
                S2[11] = mul_f32x2(S2[11], alpha2);
                S2[12] = mul_f32x2(S2[12], alpha2);
                S2[13] = mul_f32x2(S2[13], alpha2);
                S2[14] = mul_f32x2(S2[14], alpha2);
                S2[15] = mul_f32x2(S2[15], alpha2);
                S2[16] = mul_f32x2(S2[16], alpha2);
                S2[17] = mul_f32x2(S2[17], alpha2);
                S2[18] = mul_f32x2(S2[18], alpha2);
                S2[19] = mul_f32x2(S2[19], alpha2);
                S2[20] = mul_f32x2(S2[20], alpha2);
                S2[21] = mul_f32x2(S2[21], alpha2);
                S2[22] = mul_f32x2(S2[22], alpha2);
                S2[23] = mul_f32x2(S2[23], alpha2);
                S2[24] = mul_f32x2(S2[24], alpha2);
                S2[25] = mul_f32x2(S2[25], alpha2);
                S2[26] = mul_f32x2(S2[26], alpha2);
                S2[27] = mul_f32x2(S2[27], alpha2);
                S2[28] = mul_f32x2(S2[28], alpha2);
                S2[29] = mul_f32x2(S2[29], alpha2);
                S2[30] = mul_f32x2(S2[30], alpha2);
                S2[31] = mul_f32x2(S2[31], alpha2);
                S2[32] = mul_f32x2(S2[32], alpha2);
                S2[33] = mul_f32x2(S2[33], alpha2);
                S2[34] = mul_f32x2(S2[34], alpha2);
                S2[35] = mul_f32x2(S2[35], alpha2);
                S2[36] = mul_f32x2(S2[36], alpha2);
                S2[37] = mul_f32x2(S2[37], alpha2);
                S2[38] = mul_f32x2(S2[38], alpha2);
                S2[39] = mul_f32x2(S2[39], alpha2);
                S2[40] = mul_f32x2(S2[40], alpha2);
                S2[41] = mul_f32x2(S2[41], alpha2);
                S2[42] = mul_f32x2(S2[42], alpha2);
                S2[43] = mul_f32x2(S2[43], alpha2);
                S2[44] = mul_f32x2(S2[44], alpha2);
                S2[45] = mul_f32x2(S2[45], alpha2);
                S2[46] = mul_f32x2(S2[46], alpha2);
                S2[47] = mul_f32x2(S2[47], alpha2);
                S2[48] = mul_f32x2(S2[48], alpha2);
                S2[49] = mul_f32x2(S2[49], alpha2);
                S2[50] = mul_f32x2(S2[50], alpha2);
                S2[51] = mul_f32x2(S2[51], alpha2);
                S2[52] = mul_f32x2(S2[52], alpha2);
                S2[53] = mul_f32x2(S2[53], alpha2);
                S2[54] = mul_f32x2(S2[54], alpha2);
                S2[55] = mul_f32x2(S2[55], alpha2);
                S2[56] = mul_f32x2(S2[56], alpha2);
                S2[57] = mul_f32x2(S2[57], alpha2);
                S2[58] = mul_f32x2(S2[58], alpha2);
                S2[59] = mul_f32x2(S2[59], alpha2);
                S2[60] = mul_f32x2(S2[60], alpha2);
                S2[61] = mul_f32x2(S2[61], alpha2);
                S2[62] = mul_f32x2(S2[62], alpha2);
                S2[63] = mul_f32x2(S2[63], alpha2);
#endif
                int m_0 = t_1;
                unsigned int kbase_0 = sK_addr + (unsigned int)(m_0 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(kbase_0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(kbase_0 + 64));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(kbase_0 + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(kbase_0 + 192));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 3]))
                    : "r"(kbase_0 + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 3]))
                    : "r"(kbase_0 + 320));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 3]))
                    : "r"(kbase_0 + 384));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 3]))
                    : "r"(kbase_0 + 448));
#if __CUDA_ARCH__ == 900
#else
                k2[0] = make_float2(k_regs[0], k_regs[1]);
                k2[1] = make_float2(k_regs[2], k_regs[3]);
                k2[2] = make_float2(k_regs[4], k_regs[5]);
                k2[3] = make_float2(k_regs[6], k_regs[7]);
                k2[4] = make_float2(k_regs[8], k_regs[9]);
                k2[5] = make_float2(k_regs[10], k_regs[11]);
                k2[6] = make_float2(k_regs[12], k_regs[13]);
                k2[7] = make_float2(k_regs[14], k_regs[15]);
                k2[8] = make_float2(k_regs[16], k_regs[17]);
                k2[9] = make_float2(k_regs[18], k_regs[19]);
                k2[10] = make_float2(k_regs[20], k_regs[21]);
                k2[11] = make_float2(k_regs[22], k_regs[23]);
                k2[12] = make_float2(k_regs[24], k_regs[25]);
                k2[13] = make_float2(k_regs[26], k_regs[27]);
                k2[14] = make_float2(k_regs[28], k_regs[29]);
                k2[15] = make_float2(k_regs[30], k_regs[31]);
#endif
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 3]))
                    : "r"(sV_addr + (unsigned int)(m_0 * 256) + group_byte));
                float beta_0 = sBeta[m_0];
#if __CUDA_ARCH__ == 900
                float acc0_x = 0.0f;
                float acc0_y = 0.0f;
                float acc1_x = 0.0f;
                float acc1_y = 0.0f;
                float _fma_47;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_47) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x));
                acc0_x = _fma_47;
                float _fma_48;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_48) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y));
                acc0_y = _fma_48;
                float _fma_49;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_49) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x));
                acc1_x = _fma_49;
                float _fma_50;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_50) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y));
                acc1_y = _fma_50;
                float _fma_51;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_51) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x));
                acc0_x = _fma_51;
                float _fma_52;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_52) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y));
                acc0_y = _fma_52;
                float _fma_53;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_53) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x));
                acc1_x = _fma_53;
                float _fma_54;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_54) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y));
                acc1_y = _fma_54;
                float _fma_55;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_55) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x));
                acc0_x = _fma_55;
                float _fma_56;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_56) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y));
                acc0_y = _fma_56;
                float _fma_57;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_57) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x));
                acc1_x = _fma_57;
                float _fma_58;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_58) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y));
                acc1_y = _fma_58;
                float _fma_59;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_59) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x));
                acc0_x = _fma_59;
                float _fma_60;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_60) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y));
                acc0_y = _fma_60;
                float _fma_61;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_61) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x));
                acc1_x = _fma_61;
                float _fma_62;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_62) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y));
                acc1_y = _fma_62;
                float _fma_63;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_63) : "f"(S[16]), "f"(k_regs[16]), "f"(acc0_x));
                acc0_x = _fma_63;
                float _fma_64;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_64) : "f"(S[17]), "f"(k_regs[17]), "f"(acc0_y));
                acc0_y = _fma_64;
                float _fma_65;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_65) : "f"(S[18]), "f"(k_regs[18]), "f"(acc1_x));
                acc1_x = _fma_65;
                float _fma_66;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_66) : "f"(S[19]), "f"(k_regs[19]), "f"(acc1_y));
                acc1_y = _fma_66;
                float _fma_67;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_67) : "f"(S[20]), "f"(k_regs[20]), "f"(acc0_x));
                acc0_x = _fma_67;
                float _fma_68;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_68) : "f"(S[21]), "f"(k_regs[21]), "f"(acc0_y));
                acc0_y = _fma_68;
                float _fma_69;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_69) : "f"(S[22]), "f"(k_regs[22]), "f"(acc1_x));
                acc1_x = _fma_69;
                float _fma_70;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_70) : "f"(S[23]), "f"(k_regs[23]), "f"(acc1_y));
                acc1_y = _fma_70;
                float _fma_71;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_71) : "f"(S[24]), "f"(k_regs[24]), "f"(acc0_x));
                acc0_x = _fma_71;
                float _fma_72;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_72) : "f"(S[25]), "f"(k_regs[25]), "f"(acc0_y));
                acc0_y = _fma_72;
                float _fma_73;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_73) : "f"(S[26]), "f"(k_regs[26]), "f"(acc1_x));
                acc1_x = _fma_73;
                float _fma_74;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_74) : "f"(S[27]), "f"(k_regs[27]), "f"(acc1_y));
                acc1_y = _fma_74;
                float _fma_75;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_75) : "f"(S[28]), "f"(k_regs[28]), "f"(acc0_x));
                acc0_x = _fma_75;
                float _fma_76;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_76) : "f"(S[29]), "f"(k_regs[29]), "f"(acc0_y));
                acc0_y = _fma_76;
                float _fma_77;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_77) : "f"(S[30]), "f"(k_regs[30]), "f"(acc1_x));
                acc1_x = _fma_77;
                float _fma_78;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_78) : "f"(S[31]), "f"(k_regs[31]), "f"(acc1_y));
                acc1_y = _fma_78;
                float _add_79;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_79) : "f"(acc0_x), "f"(acc1_x));
                float _add_80;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_80) : "f"(acc0_y), "f"(acc1_y));
                float dot = _add_79 + _add_80;
                float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, dot, 1);
                dot = dot + _shfl_xor_sync_81;
                float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, dot, 2);
                dot = dot + _shfl_xor_sync_82;
#else
                float2 acc0 = make_float2(0.0f, 0.0f);
                acc0 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[8], k2[8], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[9], k2[9], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[10], k2[10], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[11], k2[11], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[12], k2[12], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[13], k2[13], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[14], k2[14], acc0);
                acc0 = fma_f32x2_rn_ftz(S2[15], k2[15], acc0);
                float dot = acc0.x + acc0.y;
                float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, dot, 1);
                dot = dot + _shfl_xor_sync_43;
                float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, dot, 2);
                dot = dot + _shfl_xor_sync_44;
#endif
                float vn_0 = (v_regs[0] - dot) * beta_0;
#if __CUDA_ARCH__ == 900
                float _fma_83;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_83) : "f"(k_regs[0]), "f"(vn_0), "f"(S[0]));
                S[0] = _fma_83;
                float _fma_84;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_84) : "f"(k_regs[1]), "f"(vn_0), "f"(S[1]));
                S[1] = _fma_84;
                float _fma_85;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_85) : "f"(k_regs[2]), "f"(vn_0), "f"(S[2]));
                S[2] = _fma_85;
                float _fma_86;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_86) : "f"(k_regs[3]), "f"(vn_0), "f"(S[3]));
                S[3] = _fma_86;
                float _fma_87;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_87) : "f"(k_regs[4]), "f"(vn_0), "f"(S[4]));
                S[4] = _fma_87;
                float _fma_88;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_88) : "f"(k_regs[5]), "f"(vn_0), "f"(S[5]));
                S[5] = _fma_88;
                float _fma_89;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_89) : "f"(k_regs[6]), "f"(vn_0), "f"(S[6]));
                S[6] = _fma_89;
                float _fma_90;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_90) : "f"(k_regs[7]), "f"(vn_0), "f"(S[7]));
                S[7] = _fma_90;
                float _fma_91;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_91) : "f"(k_regs[8]), "f"(vn_0), "f"(S[8]));
                S[8] = _fma_91;
                float _fma_92;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_92) : "f"(k_regs[9]), "f"(vn_0), "f"(S[9]));
                S[9] = _fma_92;
                float _fma_93;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_93) : "f"(k_regs[10]), "f"(vn_0), "f"(S[10]));
                S[10] = _fma_93;
                float _fma_94;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_94) : "f"(k_regs[11]), "f"(vn_0), "f"(S[11]));
                S[11] = _fma_94;
                float _fma_95;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_95) : "f"(k_regs[12]), "f"(vn_0), "f"(S[12]));
                S[12] = _fma_95;
                float _fma_96;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_96) : "f"(k_regs[13]), "f"(vn_0), "f"(S[13]));
                S[13] = _fma_96;
                float _fma_97;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_97) : "f"(k_regs[14]), "f"(vn_0), "f"(S[14]));
                S[14] = _fma_97;
                float _fma_98;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_98) : "f"(k_regs[15]), "f"(vn_0), "f"(S[15]));
                S[15] = _fma_98;
                float _fma_99;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_99) : "f"(k_regs[16]), "f"(vn_0), "f"(S[16]));
                S[16] = _fma_99;
                float _fma_100;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_100) : "f"(k_regs[17]), "f"(vn_0), "f"(S[17]));
                S[17] = _fma_100;
                float _fma_101;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_101) : "f"(k_regs[18]), "f"(vn_0), "f"(S[18]));
                S[18] = _fma_101;
                float _fma_102;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_102) : "f"(k_regs[19]), "f"(vn_0), "f"(S[19]));
                S[19] = _fma_102;
                float _fma_103;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_103) : "f"(k_regs[20]), "f"(vn_0), "f"(S[20]));
                S[20] = _fma_103;
                float _fma_104;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_104) : "f"(k_regs[21]), "f"(vn_0), "f"(S[21]));
                S[21] = _fma_104;
                float _fma_105;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_105) : "f"(k_regs[22]), "f"(vn_0), "f"(S[22]));
                S[22] = _fma_105;
                float _fma_106;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_106) : "f"(k_regs[23]), "f"(vn_0), "f"(S[23]));
                S[23] = _fma_106;
                float _fma_107;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_107) : "f"(k_regs[24]), "f"(vn_0), "f"(S[24]));
                S[24] = _fma_107;
                float _fma_108;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_108) : "f"(k_regs[25]), "f"(vn_0), "f"(S[25]));
                S[25] = _fma_108;
                float _fma_109;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_109) : "f"(k_regs[26]), "f"(vn_0), "f"(S[26]));
                S[26] = _fma_109;
                float _fma_110;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_110) : "f"(k_regs[27]), "f"(vn_0), "f"(S[27]));
                S[27] = _fma_110;
                float _fma_111;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_111) : "f"(k_regs[28]), "f"(vn_0), "f"(S[28]));
                S[28] = _fma_111;
                float _fma_112;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_112) : "f"(k_regs[29]), "f"(vn_0), "f"(S[29]));
                S[29] = _fma_112;
                float _fma_113;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_113) : "f"(k_regs[30]), "f"(vn_0), "f"(S[30]));
                S[30] = _fma_113;
                float _fma_114;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_114) : "f"(k_regs[31]), "f"(vn_0), "f"(S[31]));
                S[31] = _fma_114;
                float acc0_x_0 = 0.0f;
                float acc0_y_0 = 0.0f;
                float acc1_x_0 = 0.0f;
                float acc1_y_0 = 0.0f;
                float _fma_115;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_115) : "f"(S[32]), "f"(k_regs[0]), "f"(acc0_x_0));
                acc0_x_0 = _fma_115;
                float _fma_116;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_116) : "f"(S[33]), "f"(k_regs[1]), "f"(acc0_y_0));
                acc0_y_0 = _fma_116;
                float _fma_117;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_117) : "f"(S[34]), "f"(k_regs[2]), "f"(acc1_x_0));
                acc1_x_0 = _fma_117;
                float _fma_118;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_118) : "f"(S[35]), "f"(k_regs[3]), "f"(acc1_y_0));
                acc1_y_0 = _fma_118;
                float _fma_119;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_119) : "f"(S[36]), "f"(k_regs[4]), "f"(acc0_x_0));
                acc0_x_0 = _fma_119;
                float _fma_120;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_120) : "f"(S[37]), "f"(k_regs[5]), "f"(acc0_y_0));
                acc0_y_0 = _fma_120;
                float _fma_121;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_121) : "f"(S[38]), "f"(k_regs[6]), "f"(acc1_x_0));
                acc1_x_0 = _fma_121;
                float _fma_122;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_122) : "f"(S[39]), "f"(k_regs[7]), "f"(acc1_y_0));
                acc1_y_0 = _fma_122;
                float _fma_123;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_123) : "f"(S[40]), "f"(k_regs[8]), "f"(acc0_x_0));
                acc0_x_0 = _fma_123;
                float _fma_124;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_124) : "f"(S[41]), "f"(k_regs[9]), "f"(acc0_y_0));
                acc0_y_0 = _fma_124;
                float _fma_125;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_125) : "f"(S[42]), "f"(k_regs[10]), "f"(acc1_x_0));
                acc1_x_0 = _fma_125;
                float _fma_126;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_126) : "f"(S[43]), "f"(k_regs[11]), "f"(acc1_y_0));
                acc1_y_0 = _fma_126;
                float _fma_127;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_127) : "f"(S[44]), "f"(k_regs[12]), "f"(acc0_x_0));
                acc0_x_0 = _fma_127;
                float _fma_128;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_128) : "f"(S[45]), "f"(k_regs[13]), "f"(acc0_y_0));
                acc0_y_0 = _fma_128;
                float _fma_129;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_129) : "f"(S[46]), "f"(k_regs[14]), "f"(acc1_x_0));
                acc1_x_0 = _fma_129;
                float _fma_130;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_130) : "f"(S[47]), "f"(k_regs[15]), "f"(acc1_y_0));
                acc1_y_0 = _fma_130;
                float _fma_131;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_131) : "f"(S[48]), "f"(k_regs[16]), "f"(acc0_x_0));
                acc0_x_0 = _fma_131;
                float _fma_132;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_132) : "f"(S[49]), "f"(k_regs[17]), "f"(acc0_y_0));
                acc0_y_0 = _fma_132;
                float _fma_133;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_133) : "f"(S[50]), "f"(k_regs[18]), "f"(acc1_x_0));
                acc1_x_0 = _fma_133;
                float _fma_134;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_134) : "f"(S[51]), "f"(k_regs[19]), "f"(acc1_y_0));
                acc1_y_0 = _fma_134;
                float _fma_135;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_135) : "f"(S[52]), "f"(k_regs[20]), "f"(acc0_x_0));
                acc0_x_0 = _fma_135;
                float _fma_136;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_136) : "f"(S[53]), "f"(k_regs[21]), "f"(acc0_y_0));
                acc0_y_0 = _fma_136;
                float _fma_137;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_137) : "f"(S[54]), "f"(k_regs[22]), "f"(acc1_x_0));
                acc1_x_0 = _fma_137;
                float _fma_138;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_138) : "f"(S[55]), "f"(k_regs[23]), "f"(acc1_y_0));
                acc1_y_0 = _fma_138;
                float _fma_139;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_139) : "f"(S[56]), "f"(k_regs[24]), "f"(acc0_x_0));
                acc0_x_0 = _fma_139;
                float _fma_140;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_140) : "f"(S[57]), "f"(k_regs[25]), "f"(acc0_y_0));
                acc0_y_0 = _fma_140;
                float _fma_141;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_141) : "f"(S[58]), "f"(k_regs[26]), "f"(acc1_x_0));
                acc1_x_0 = _fma_141;
                float _fma_142;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_142) : "f"(S[59]), "f"(k_regs[27]), "f"(acc1_y_0));
                acc1_y_0 = _fma_142;
                float _fma_143;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_143) : "f"(S[60]), "f"(k_regs[28]), "f"(acc0_x_0));
                acc0_x_0 = _fma_143;
                float _fma_144;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_144) : "f"(S[61]), "f"(k_regs[29]), "f"(acc0_y_0));
                acc0_y_0 = _fma_144;
                float _fma_145;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_145) : "f"(S[62]), "f"(k_regs[30]), "f"(acc1_x_0));
                acc1_x_0 = _fma_145;
                float _fma_146;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_146) : "f"(S[63]), "f"(k_regs[31]), "f"(acc1_y_0));
                acc1_y_0 = _fma_146;
                float _add_147;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_147) : "f"(acc0_x_0), "f"(acc1_x_0));
                float _add_148;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_148) : "f"(acc0_y_0), "f"(acc1_y_0));
                float dot_0 = _add_147 + _add_148;
                float _shfl_xor_sync_149 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 1);
                dot_0 = dot_0 + _shfl_xor_sync_149;
                float _shfl_xor_sync_150 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 2);
                dot_0 = dot_0 + _shfl_xor_sync_150;
#else
                float2 vn2_0 = make_float2(vn_0, vn_0);
                S2[0] = fma_f32x2_rn_ftz(k2[0], vn2_0, S2[0]);
                S2[1] = fma_f32x2_rn_ftz(k2[1], vn2_0, S2[1]);
                S2[2] = fma_f32x2_rn_ftz(k2[2], vn2_0, S2[2]);
                S2[3] = fma_f32x2_rn_ftz(k2[3], vn2_0, S2[3]);
                S2[4] = fma_f32x2_rn_ftz(k2[4], vn2_0, S2[4]);
                S2[5] = fma_f32x2_rn_ftz(k2[5], vn2_0, S2[5]);
                S2[6] = fma_f32x2_rn_ftz(k2[6], vn2_0, S2[6]);
                S2[7] = fma_f32x2_rn_ftz(k2[7], vn2_0, S2[7]);
                S2[8] = fma_f32x2_rn_ftz(k2[8], vn2_0, S2[8]);
                S2[9] = fma_f32x2_rn_ftz(k2[9], vn2_0, S2[9]);
                S2[10] = fma_f32x2_rn_ftz(k2[10], vn2_0, S2[10]);
                S2[11] = fma_f32x2_rn_ftz(k2[11], vn2_0, S2[11]);
                S2[12] = fma_f32x2_rn_ftz(k2[12], vn2_0, S2[12]);
                S2[13] = fma_f32x2_rn_ftz(k2[13], vn2_0, S2[13]);
                S2[14] = fma_f32x2_rn_ftz(k2[14], vn2_0, S2[14]);
                S2[15] = fma_f32x2_rn_ftz(k2[15], vn2_0, S2[15]);
                float2 acc0_0 = make_float2(0.0f, 0.0f);
                acc0_0 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[24], k2[8], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[25], k2[9], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[26], k2[10], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[27], k2[11], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[28], k2[12], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[29], k2[13], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[30], k2[14], acc0_0);
                acc0_0 = fma_f32x2_rn_ftz(S2[31], k2[15], acc0_0);
                float dot_0 = acc0_0.x + acc0_0.y;
                float _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 1);
                dot_0 = dot_0 + _shfl_xor_sync_45;
                float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 2);
                dot_0 = dot_0 + _shfl_xor_sync_46;
#endif
                float vn_1 = (v_regs[1] - dot_0) * beta_0;
#if __CUDA_ARCH__ == 900
                float _fma_151;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_151) : "f"(k_regs[0]), "f"(vn_1), "f"(S[32]));
                S[32] = _fma_151;
                float _fma_152;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_152) : "f"(k_regs[1]), "f"(vn_1), "f"(S[33]));
                S[33] = _fma_152;
                float _fma_153;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_153) : "f"(k_regs[2]), "f"(vn_1), "f"(S[34]));
                S[34] = _fma_153;
                float _fma_154;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_154) : "f"(k_regs[3]), "f"(vn_1), "f"(S[35]));
                S[35] = _fma_154;
                float _fma_155;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_155) : "f"(k_regs[4]), "f"(vn_1), "f"(S[36]));
                S[36] = _fma_155;
                float _fma_156;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_156) : "f"(k_regs[5]), "f"(vn_1), "f"(S[37]));
                S[37] = _fma_156;
                float _fma_157;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_157) : "f"(k_regs[6]), "f"(vn_1), "f"(S[38]));
                S[38] = _fma_157;
                float _fma_158;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_158) : "f"(k_regs[7]), "f"(vn_1), "f"(S[39]));
                S[39] = _fma_158;
                float _fma_159;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_159) : "f"(k_regs[8]), "f"(vn_1), "f"(S[40]));
                S[40] = _fma_159;
                float _fma_160;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_160) : "f"(k_regs[9]), "f"(vn_1), "f"(S[41]));
                S[41] = _fma_160;
                float _fma_161;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_161) : "f"(k_regs[10]), "f"(vn_1), "f"(S[42]));
                S[42] = _fma_161;
                float _fma_162;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_162) : "f"(k_regs[11]), "f"(vn_1), "f"(S[43]));
                S[43] = _fma_162;
                float _fma_163;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_163) : "f"(k_regs[12]), "f"(vn_1), "f"(S[44]));
                S[44] = _fma_163;
                float _fma_164;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_164) : "f"(k_regs[13]), "f"(vn_1), "f"(S[45]));
                S[45] = _fma_164;
                float _fma_165;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_165) : "f"(k_regs[14]), "f"(vn_1), "f"(S[46]));
                S[46] = _fma_165;
                float _fma_166;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_166) : "f"(k_regs[15]), "f"(vn_1), "f"(S[47]));
                S[47] = _fma_166;
                float _fma_167;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_167) : "f"(k_regs[16]), "f"(vn_1), "f"(S[48]));
                S[48] = _fma_167;
                float _fma_168;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_168) : "f"(k_regs[17]), "f"(vn_1), "f"(S[49]));
                S[49] = _fma_168;
                float _fma_169;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_169) : "f"(k_regs[18]), "f"(vn_1), "f"(S[50]));
                S[50] = _fma_169;
                float _fma_170;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_170) : "f"(k_regs[19]), "f"(vn_1), "f"(S[51]));
                S[51] = _fma_170;
                float _fma_171;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_171) : "f"(k_regs[20]), "f"(vn_1), "f"(S[52]));
                S[52] = _fma_171;
                float _fma_172;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_172) : "f"(k_regs[21]), "f"(vn_1), "f"(S[53]));
                S[53] = _fma_172;
                float _fma_173;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_173) : "f"(k_regs[22]), "f"(vn_1), "f"(S[54]));
                S[54] = _fma_173;
                float _fma_174;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_174) : "f"(k_regs[23]), "f"(vn_1), "f"(S[55]));
                S[55] = _fma_174;
                float _fma_175;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_175) : "f"(k_regs[24]), "f"(vn_1), "f"(S[56]));
                S[56] = _fma_175;
                float _fma_176;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_176) : "f"(k_regs[25]), "f"(vn_1), "f"(S[57]));
                S[57] = _fma_176;
                float _fma_177;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_177) : "f"(k_regs[26]), "f"(vn_1), "f"(S[58]));
                S[58] = _fma_177;
                float _fma_178;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_178) : "f"(k_regs[27]), "f"(vn_1), "f"(S[59]));
                S[59] = _fma_178;
                float _fma_179;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_179) : "f"(k_regs[28]), "f"(vn_1), "f"(S[60]));
                S[60] = _fma_179;
                float _fma_180;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_180) : "f"(k_regs[29]), "f"(vn_1), "f"(S[61]));
                S[61] = _fma_180;
                float _fma_181;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_181) : "f"(k_regs[30]), "f"(vn_1), "f"(S[62]));
                S[62] = _fma_181;
                float _fma_182;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_182) : "f"(k_regs[31]), "f"(vn_1), "f"(S[63]));
                S[63] = _fma_182;
                float acc0_x_1 = 0.0f;
                float acc0_y_1 = 0.0f;
                float acc1_x_1 = 0.0f;
                float acc1_y_1 = 0.0f;
                float _fma_183;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_183) : "f"(S[64]), "f"(k_regs[0]), "f"(acc0_x_1));
                acc0_x_1 = _fma_183;
                float _fma_184;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_184) : "f"(S[65]), "f"(k_regs[1]), "f"(acc0_y_1));
                acc0_y_1 = _fma_184;
                float _fma_185;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_185) : "f"(S[66]), "f"(k_regs[2]), "f"(acc1_x_1));
                acc1_x_1 = _fma_185;
                float _fma_186;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_186) : "f"(S[67]), "f"(k_regs[3]), "f"(acc1_y_1));
                acc1_y_1 = _fma_186;
                float _fma_187;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_187) : "f"(S[68]), "f"(k_regs[4]), "f"(acc0_x_1));
                acc0_x_1 = _fma_187;
                float _fma_188;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_188) : "f"(S[69]), "f"(k_regs[5]), "f"(acc0_y_1));
                acc0_y_1 = _fma_188;
                float _fma_189;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_189) : "f"(S[70]), "f"(k_regs[6]), "f"(acc1_x_1));
                acc1_x_1 = _fma_189;
                float _fma_190;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_190) : "f"(S[71]), "f"(k_regs[7]), "f"(acc1_y_1));
                acc1_y_1 = _fma_190;
                float _fma_191;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_191) : "f"(S[72]), "f"(k_regs[8]), "f"(acc0_x_1));
                acc0_x_1 = _fma_191;
                float _fma_192;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_192) : "f"(S[73]), "f"(k_regs[9]), "f"(acc0_y_1));
                acc0_y_1 = _fma_192;
                float _fma_193;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_193) : "f"(S[74]), "f"(k_regs[10]), "f"(acc1_x_1));
                acc1_x_1 = _fma_193;
                float _fma_194;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_194) : "f"(S[75]), "f"(k_regs[11]), "f"(acc1_y_1));
                acc1_y_1 = _fma_194;
                float _fma_195;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_195) : "f"(S[76]), "f"(k_regs[12]), "f"(acc0_x_1));
                acc0_x_1 = _fma_195;
                float _fma_196;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_196) : "f"(S[77]), "f"(k_regs[13]), "f"(acc0_y_1));
                acc0_y_1 = _fma_196;
                float _fma_197;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_197) : "f"(S[78]), "f"(k_regs[14]), "f"(acc1_x_1));
                acc1_x_1 = _fma_197;
                float _fma_198;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_198) : "f"(S[79]), "f"(k_regs[15]), "f"(acc1_y_1));
                acc1_y_1 = _fma_198;
                float _fma_199;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_199) : "f"(S[80]), "f"(k_regs[16]), "f"(acc0_x_1));
                acc0_x_1 = _fma_199;
                float _fma_200;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_200) : "f"(S[81]), "f"(k_regs[17]), "f"(acc0_y_1));
                acc0_y_1 = _fma_200;
                float _fma_201;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_201) : "f"(S[82]), "f"(k_regs[18]), "f"(acc1_x_1));
                acc1_x_1 = _fma_201;
                float _fma_202;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_202) : "f"(S[83]), "f"(k_regs[19]), "f"(acc1_y_1));
                acc1_y_1 = _fma_202;
                float _fma_203;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_203) : "f"(S[84]), "f"(k_regs[20]), "f"(acc0_x_1));
                acc0_x_1 = _fma_203;
                float _fma_204;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_204) : "f"(S[85]), "f"(k_regs[21]), "f"(acc0_y_1));
                acc0_y_1 = _fma_204;
                float _fma_205;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_205) : "f"(S[86]), "f"(k_regs[22]), "f"(acc1_x_1));
                acc1_x_1 = _fma_205;
                float _fma_206;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_206) : "f"(S[87]), "f"(k_regs[23]), "f"(acc1_y_1));
                acc1_y_1 = _fma_206;
                float _fma_207;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_207) : "f"(S[88]), "f"(k_regs[24]), "f"(acc0_x_1));
                acc0_x_1 = _fma_207;
                float _fma_208;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_208) : "f"(S[89]), "f"(k_regs[25]), "f"(acc0_y_1));
                acc0_y_1 = _fma_208;
                float _fma_209;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_209) : "f"(S[90]), "f"(k_regs[26]), "f"(acc1_x_1));
                acc1_x_1 = _fma_209;
                float _fma_210;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_210) : "f"(S[91]), "f"(k_regs[27]), "f"(acc1_y_1));
                acc1_y_1 = _fma_210;
                float _fma_211;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_211) : "f"(S[92]), "f"(k_regs[28]), "f"(acc0_x_1));
                acc0_x_1 = _fma_211;
                float _fma_212;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_212) : "f"(S[93]), "f"(k_regs[29]), "f"(acc0_y_1));
                acc0_y_1 = _fma_212;
                float _fma_213;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_213) : "f"(S[94]), "f"(k_regs[30]), "f"(acc1_x_1));
                acc1_x_1 = _fma_213;
                float _fma_214;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_214) : "f"(S[95]), "f"(k_regs[31]), "f"(acc1_y_1));
                acc1_y_1 = _fma_214;
                float _add_215;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_215) : "f"(acc0_x_1), "f"(acc1_x_1));
                float _add_216;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_216) : "f"(acc0_y_1), "f"(acc1_y_1));
                float dot_1 = _add_215 + _add_216;
                float _shfl_xor_sync_217 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 1);
                dot_1 = dot_1 + _shfl_xor_sync_217;
                float _shfl_xor_sync_218 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 2);
                dot_1 = dot_1 + _shfl_xor_sync_218;
#else
                float2 vn2_1 = make_float2(vn_1, vn_1);
                S2[16] = fma_f32x2_rn_ftz(k2[0], vn2_1, S2[16]);
                S2[17] = fma_f32x2_rn_ftz(k2[1], vn2_1, S2[17]);
                S2[18] = fma_f32x2_rn_ftz(k2[2], vn2_1, S2[18]);
                S2[19] = fma_f32x2_rn_ftz(k2[3], vn2_1, S2[19]);
                S2[20] = fma_f32x2_rn_ftz(k2[4], vn2_1, S2[20]);
                S2[21] = fma_f32x2_rn_ftz(k2[5], vn2_1, S2[21]);
                S2[22] = fma_f32x2_rn_ftz(k2[6], vn2_1, S2[22]);
                S2[23] = fma_f32x2_rn_ftz(k2[7], vn2_1, S2[23]);
                S2[24] = fma_f32x2_rn_ftz(k2[8], vn2_1, S2[24]);
                S2[25] = fma_f32x2_rn_ftz(k2[9], vn2_1, S2[25]);
                S2[26] = fma_f32x2_rn_ftz(k2[10], vn2_1, S2[26]);
                S2[27] = fma_f32x2_rn_ftz(k2[11], vn2_1, S2[27]);
                S2[28] = fma_f32x2_rn_ftz(k2[12], vn2_1, S2[28]);
                S2[29] = fma_f32x2_rn_ftz(k2[13], vn2_1, S2[29]);
                S2[30] = fma_f32x2_rn_ftz(k2[14], vn2_1, S2[30]);
                S2[31] = fma_f32x2_rn_ftz(k2[15], vn2_1, S2[31]);
                float2 acc0_1 = make_float2(0.0f, 0.0f);
                acc0_1 = fma_f32x2_rn_ftz(S2[32], k2[0], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[33], k2[1], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[34], k2[2], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[35], k2[3], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[36], k2[4], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[37], k2[5], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[38], k2[6], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[39], k2[7], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[40], k2[8], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[41], k2[9], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[42], k2[10], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[43], k2[11], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[44], k2[12], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[45], k2[13], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[46], k2[14], acc0_1);
                acc0_1 = fma_f32x2_rn_ftz(S2[47], k2[15], acc0_1);
                float dot_1 = acc0_1.x + acc0_1.y;
                float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 1);
                dot_1 = dot_1 + _shfl_xor_sync_47;
                float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 2);
                dot_1 = dot_1 + _shfl_xor_sync_48;
#endif
                float vn_2 = (v_regs[2] - dot_1) * beta_0;
#if __CUDA_ARCH__ == 900
                float _fma_219;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_219) : "f"(k_regs[0]), "f"(vn_2), "f"(S[64]));
                S[64] = _fma_219;
                float _fma_220;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_220) : "f"(k_regs[1]), "f"(vn_2), "f"(S[65]));
                S[65] = _fma_220;
                float _fma_221;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_221) : "f"(k_regs[2]), "f"(vn_2), "f"(S[66]));
                S[66] = _fma_221;
                float _fma_222;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_222) : "f"(k_regs[3]), "f"(vn_2), "f"(S[67]));
                S[67] = _fma_222;
                float _fma_223;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_223) : "f"(k_regs[4]), "f"(vn_2), "f"(S[68]));
                S[68] = _fma_223;
                float _fma_224;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_224) : "f"(k_regs[5]), "f"(vn_2), "f"(S[69]));
                S[69] = _fma_224;
                float _fma_225;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_225) : "f"(k_regs[6]), "f"(vn_2), "f"(S[70]));
                S[70] = _fma_225;
                float _fma_226;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_226) : "f"(k_regs[7]), "f"(vn_2), "f"(S[71]));
                S[71] = _fma_226;
                float _fma_227;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_227) : "f"(k_regs[8]), "f"(vn_2), "f"(S[72]));
                S[72] = _fma_227;
                float _fma_228;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_228) : "f"(k_regs[9]), "f"(vn_2), "f"(S[73]));
                S[73] = _fma_228;
                float _fma_229;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_229) : "f"(k_regs[10]), "f"(vn_2), "f"(S[74]));
                S[74] = _fma_229;
                float _fma_230;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_230) : "f"(k_regs[11]), "f"(vn_2), "f"(S[75]));
                S[75] = _fma_230;
                float _fma_231;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_231) : "f"(k_regs[12]), "f"(vn_2), "f"(S[76]));
                S[76] = _fma_231;
                float _fma_232;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_232) : "f"(k_regs[13]), "f"(vn_2), "f"(S[77]));
                S[77] = _fma_232;
                float _fma_233;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_233) : "f"(k_regs[14]), "f"(vn_2), "f"(S[78]));
                S[78] = _fma_233;
                float _fma_234;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_234) : "f"(k_regs[15]), "f"(vn_2), "f"(S[79]));
                S[79] = _fma_234;
                float _fma_235;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_235) : "f"(k_regs[16]), "f"(vn_2), "f"(S[80]));
                S[80] = _fma_235;
                float _fma_236;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_236) : "f"(k_regs[17]), "f"(vn_2), "f"(S[81]));
                S[81] = _fma_236;
                float _fma_237;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_237) : "f"(k_regs[18]), "f"(vn_2), "f"(S[82]));
                S[82] = _fma_237;
                float _fma_238;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_238) : "f"(k_regs[19]), "f"(vn_2), "f"(S[83]));
                S[83] = _fma_238;
                float _fma_239;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_239) : "f"(k_regs[20]), "f"(vn_2), "f"(S[84]));
                S[84] = _fma_239;
                float _fma_240;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_240) : "f"(k_regs[21]), "f"(vn_2), "f"(S[85]));
                S[85] = _fma_240;
                float _fma_241;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_241) : "f"(k_regs[22]), "f"(vn_2), "f"(S[86]));
                S[86] = _fma_241;
                float _fma_242;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_242) : "f"(k_regs[23]), "f"(vn_2), "f"(S[87]));
                S[87] = _fma_242;
                float _fma_243;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_243) : "f"(k_regs[24]), "f"(vn_2), "f"(S[88]));
                S[88] = _fma_243;
                float _fma_244;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_244) : "f"(k_regs[25]), "f"(vn_2), "f"(S[89]));
                S[89] = _fma_244;
                float _fma_245;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_245) : "f"(k_regs[26]), "f"(vn_2), "f"(S[90]));
                S[90] = _fma_245;
                float _fma_246;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_246) : "f"(k_regs[27]), "f"(vn_2), "f"(S[91]));
                S[91] = _fma_246;
                float _fma_247;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_247) : "f"(k_regs[28]), "f"(vn_2), "f"(S[92]));
                S[92] = _fma_247;
                float _fma_248;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_248) : "f"(k_regs[29]), "f"(vn_2), "f"(S[93]));
                S[93] = _fma_248;
                float _fma_249;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_249) : "f"(k_regs[30]), "f"(vn_2), "f"(S[94]));
                S[94] = _fma_249;
                float _fma_250;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_250) : "f"(k_regs[31]), "f"(vn_2), "f"(S[95]));
                S[95] = _fma_250;
                float acc0_x_2 = 0.0f;
                float acc0_y_2 = 0.0f;
                float acc1_x_2 = 0.0f;
                float acc1_y_2 = 0.0f;
                float _fma_251;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_251) : "f"(S[96]), "f"(k_regs[0]), "f"(acc0_x_2));
                acc0_x_2 = _fma_251;
                float _fma_252;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_252) : "f"(S[97]), "f"(k_regs[1]), "f"(acc0_y_2));
                acc0_y_2 = _fma_252;
                float _fma_253;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_253) : "f"(S[98]), "f"(k_regs[2]), "f"(acc1_x_2));
                acc1_x_2 = _fma_253;
                float _fma_254;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_254) : "f"(S[99]), "f"(k_regs[3]), "f"(acc1_y_2));
                acc1_y_2 = _fma_254;
                float _fma_255;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_255) : "f"(S[100]), "f"(k_regs[4]), "f"(acc0_x_2));
                acc0_x_2 = _fma_255;
                float _fma_256;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_256) : "f"(S[101]), "f"(k_regs[5]), "f"(acc0_y_2));
                acc0_y_2 = _fma_256;
                float _fma_257;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_257) : "f"(S[102]), "f"(k_regs[6]), "f"(acc1_x_2));
                acc1_x_2 = _fma_257;
                float _fma_258;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_258) : "f"(S[103]), "f"(k_regs[7]), "f"(acc1_y_2));
                acc1_y_2 = _fma_258;
                float _fma_259;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_259) : "f"(S[104]), "f"(k_regs[8]), "f"(acc0_x_2));
                acc0_x_2 = _fma_259;
                float _fma_260;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_260) : "f"(S[105]), "f"(k_regs[9]), "f"(acc0_y_2));
                acc0_y_2 = _fma_260;
                float _fma_261;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_261) : "f"(S[106]), "f"(k_regs[10]), "f"(acc1_x_2));
                acc1_x_2 = _fma_261;
                float _fma_262;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_262) : "f"(S[107]), "f"(k_regs[11]), "f"(acc1_y_2));
                acc1_y_2 = _fma_262;
                float _fma_263;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_263) : "f"(S[108]), "f"(k_regs[12]), "f"(acc0_x_2));
                acc0_x_2 = _fma_263;
                float _fma_264;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_264) : "f"(S[109]), "f"(k_regs[13]), "f"(acc0_y_2));
                acc0_y_2 = _fma_264;
                float _fma_265;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_265) : "f"(S[110]), "f"(k_regs[14]), "f"(acc1_x_2));
                acc1_x_2 = _fma_265;
                float _fma_266;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_266) : "f"(S[111]), "f"(k_regs[15]), "f"(acc1_y_2));
                acc1_y_2 = _fma_266;
                float _fma_267;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_267) : "f"(S[112]), "f"(k_regs[16]), "f"(acc0_x_2));
                acc0_x_2 = _fma_267;
                float _fma_268;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_268) : "f"(S[113]), "f"(k_regs[17]), "f"(acc0_y_2));
                acc0_y_2 = _fma_268;
                float _fma_269;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_269) : "f"(S[114]), "f"(k_regs[18]), "f"(acc1_x_2));
                acc1_x_2 = _fma_269;
                float _fma_270;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_270) : "f"(S[115]), "f"(k_regs[19]), "f"(acc1_y_2));
                acc1_y_2 = _fma_270;
                float _fma_271;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_271) : "f"(S[116]), "f"(k_regs[20]), "f"(acc0_x_2));
                acc0_x_2 = _fma_271;
                float _fma_272;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_272) : "f"(S[117]), "f"(k_regs[21]), "f"(acc0_y_2));
                acc0_y_2 = _fma_272;
                float _fma_273;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_273) : "f"(S[118]), "f"(k_regs[22]), "f"(acc1_x_2));
                acc1_x_2 = _fma_273;
                float _fma_274;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_274) : "f"(S[119]), "f"(k_regs[23]), "f"(acc1_y_2));
                acc1_y_2 = _fma_274;
                float _fma_275;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_275) : "f"(S[120]), "f"(k_regs[24]), "f"(acc0_x_2));
                acc0_x_2 = _fma_275;
                float _fma_276;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_276) : "f"(S[121]), "f"(k_regs[25]), "f"(acc0_y_2));
                acc0_y_2 = _fma_276;
                float _fma_277;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_277) : "f"(S[122]), "f"(k_regs[26]), "f"(acc1_x_2));
                acc1_x_2 = _fma_277;
                float _fma_278;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_278) : "f"(S[123]), "f"(k_regs[27]), "f"(acc1_y_2));
                acc1_y_2 = _fma_278;
                float _fma_279;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_279) : "f"(S[124]), "f"(k_regs[28]), "f"(acc0_x_2));
                acc0_x_2 = _fma_279;
                float _fma_280;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_280) : "f"(S[125]), "f"(k_regs[29]), "f"(acc0_y_2));
                acc0_y_2 = _fma_280;
                float _fma_281;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_281) : "f"(S[126]), "f"(k_regs[30]), "f"(acc1_x_2));
                acc1_x_2 = _fma_281;
                float _fma_282;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_282) : "f"(S[127]), "f"(k_regs[31]), "f"(acc1_y_2));
                acc1_y_2 = _fma_282;
                float _add_283;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_283) : "f"(acc0_x_2), "f"(acc1_x_2));
                float _add_284;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_284) : "f"(acc0_y_2), "f"(acc1_y_2));
                float dot_2 = _add_283 + _add_284;
                float _shfl_xor_sync_285 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 1);
                dot_2 = dot_2 + _shfl_xor_sync_285;
                float _shfl_xor_sync_286 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 2);
                dot_2 = dot_2 + _shfl_xor_sync_286;
#else
                float2 vn2_2 = make_float2(vn_2, vn_2);
                S2[32] = fma_f32x2_rn_ftz(k2[0], vn2_2, S2[32]);
                S2[33] = fma_f32x2_rn_ftz(k2[1], vn2_2, S2[33]);
                S2[34] = fma_f32x2_rn_ftz(k2[2], vn2_2, S2[34]);
                S2[35] = fma_f32x2_rn_ftz(k2[3], vn2_2, S2[35]);
                S2[36] = fma_f32x2_rn_ftz(k2[4], vn2_2, S2[36]);
                S2[37] = fma_f32x2_rn_ftz(k2[5], vn2_2, S2[37]);
                S2[38] = fma_f32x2_rn_ftz(k2[6], vn2_2, S2[38]);
                S2[39] = fma_f32x2_rn_ftz(k2[7], vn2_2, S2[39]);
                S2[40] = fma_f32x2_rn_ftz(k2[8], vn2_2, S2[40]);
                S2[41] = fma_f32x2_rn_ftz(k2[9], vn2_2, S2[41]);
                S2[42] = fma_f32x2_rn_ftz(k2[10], vn2_2, S2[42]);
                S2[43] = fma_f32x2_rn_ftz(k2[11], vn2_2, S2[43]);
                S2[44] = fma_f32x2_rn_ftz(k2[12], vn2_2, S2[44]);
                S2[45] = fma_f32x2_rn_ftz(k2[13], vn2_2, S2[45]);
                S2[46] = fma_f32x2_rn_ftz(k2[14], vn2_2, S2[46]);
                S2[47] = fma_f32x2_rn_ftz(k2[15], vn2_2, S2[47]);
                float2 acc0_2 = make_float2(0.0f, 0.0f);
                acc0_2 = fma_f32x2_rn_ftz(S2[48], k2[0], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[49], k2[1], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[50], k2[2], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[51], k2[3], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[52], k2[4], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[53], k2[5], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[54], k2[6], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[55], k2[7], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[56], k2[8], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[57], k2[9], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[58], k2[10], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[59], k2[11], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[60], k2[12], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[61], k2[13], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[62], k2[14], acc0_2);
                acc0_2 = fma_f32x2_rn_ftz(S2[63], k2[15], acc0_2);
                float dot_2 = acc0_2.x + acc0_2.y;
                float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 1);
                dot_2 = dot_2 + _shfl_xor_sync_49;
                float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 2);
                dot_2 = dot_2 + _shfl_xor_sync_50;
#endif
                float vn_3 = (v_regs[3] - dot_2) * beta_0;
#if __CUDA_ARCH__ == 900
                float _fma_287;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_287) : "f"(k_regs[0]), "f"(vn_3), "f"(S[96]));
                S[96] = _fma_287;
                float _fma_288;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_288) : "f"(k_regs[1]), "f"(vn_3), "f"(S[97]));
                S[97] = _fma_288;
                float _fma_289;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_289) : "f"(k_regs[2]), "f"(vn_3), "f"(S[98]));
                S[98] = _fma_289;
                float _fma_290;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_290) : "f"(k_regs[3]), "f"(vn_3), "f"(S[99]));
                S[99] = _fma_290;
                float _fma_291;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_291) : "f"(k_regs[4]), "f"(vn_3), "f"(S[100]));
                S[100] = _fma_291;
                float _fma_292;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_292) : "f"(k_regs[5]), "f"(vn_3), "f"(S[101]));
                S[101] = _fma_292;
                float _fma_293;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_293) : "f"(k_regs[6]), "f"(vn_3), "f"(S[102]));
                S[102] = _fma_293;
                float _fma_294;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_294) : "f"(k_regs[7]), "f"(vn_3), "f"(S[103]));
                S[103] = _fma_294;
                float _fma_295;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_295) : "f"(k_regs[8]), "f"(vn_3), "f"(S[104]));
                S[104] = _fma_295;
                float _fma_296;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_296) : "f"(k_regs[9]), "f"(vn_3), "f"(S[105]));
                S[105] = _fma_296;
                float _fma_297;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_297) : "f"(k_regs[10]), "f"(vn_3), "f"(S[106]));
                S[106] = _fma_297;
                float _fma_298;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_298) : "f"(k_regs[11]), "f"(vn_3), "f"(S[107]));
                S[107] = _fma_298;
                float _fma_299;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_299) : "f"(k_regs[12]), "f"(vn_3), "f"(S[108]));
                S[108] = _fma_299;
                float _fma_300;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_300) : "f"(k_regs[13]), "f"(vn_3), "f"(S[109]));
                S[109] = _fma_300;
                float _fma_301;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_301) : "f"(k_regs[14]), "f"(vn_3), "f"(S[110]));
                S[110] = _fma_301;
                float _fma_302;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_302) : "f"(k_regs[15]), "f"(vn_3), "f"(S[111]));
                S[111] = _fma_302;
                float _fma_303;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_303) : "f"(k_regs[16]), "f"(vn_3), "f"(S[112]));
                S[112] = _fma_303;
                float _fma_304;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_304) : "f"(k_regs[17]), "f"(vn_3), "f"(S[113]));
                S[113] = _fma_304;
                float _fma_305;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_305) : "f"(k_regs[18]), "f"(vn_3), "f"(S[114]));
                S[114] = _fma_305;
                float _fma_306;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_306) : "f"(k_regs[19]), "f"(vn_3), "f"(S[115]));
                S[115] = _fma_306;
                float _fma_307;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_307) : "f"(k_regs[20]), "f"(vn_3), "f"(S[116]));
                S[116] = _fma_307;
                float _fma_308;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_308) : "f"(k_regs[21]), "f"(vn_3), "f"(S[117]));
                S[117] = _fma_308;
                float _fma_309;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_309) : "f"(k_regs[22]), "f"(vn_3), "f"(S[118]));
                S[118] = _fma_309;
                float _fma_310;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_310) : "f"(k_regs[23]), "f"(vn_3), "f"(S[119]));
                S[119] = _fma_310;
                float _fma_311;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_311) : "f"(k_regs[24]), "f"(vn_3), "f"(S[120]));
                S[120] = _fma_311;
                float _fma_312;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_312) : "f"(k_regs[25]), "f"(vn_3), "f"(S[121]));
                S[121] = _fma_312;
                float _fma_313;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_313) : "f"(k_regs[26]), "f"(vn_3), "f"(S[122]));
                S[122] = _fma_313;
                float _fma_314;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_314) : "f"(k_regs[27]), "f"(vn_3), "f"(S[123]));
                S[123] = _fma_314;
                float _fma_315;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_315) : "f"(k_regs[28]), "f"(vn_3), "f"(S[124]));
                S[124] = _fma_315;
                float _fma_316;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_316) : "f"(k_regs[29]), "f"(vn_3), "f"(S[125]));
                S[125] = _fma_316;
                float _fma_317;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_317) : "f"(k_regs[30]), "f"(vn_3), "f"(S[126]));
                S[126] = _fma_317;
                float _fma_318;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_318) : "f"(k_regs[31]), "f"(vn_3), "f"(S[127]));
                S[127] = _fma_318;
#else
                float2 vn2_3 = make_float2(vn_3, vn_3);
                S2[48] = fma_f32x2_rn_ftz(k2[0], vn2_3, S2[48]);
                S2[49] = fma_f32x2_rn_ftz(k2[1], vn2_3, S2[49]);
                S2[50] = fma_f32x2_rn_ftz(k2[2], vn2_3, S2[50]);
                S2[51] = fma_f32x2_rn_ftz(k2[3], vn2_3, S2[51]);
                S2[52] = fma_f32x2_rn_ftz(k2[4], vn2_3, S2[52]);
                S2[53] = fma_f32x2_rn_ftz(k2[5], vn2_3, S2[53]);
                S2[54] = fma_f32x2_rn_ftz(k2[6], vn2_3, S2[54]);
                S2[55] = fma_f32x2_rn_ftz(k2[7], vn2_3, S2[55]);
                S2[56] = fma_f32x2_rn_ftz(k2[8], vn2_3, S2[56]);
                S2[57] = fma_f32x2_rn_ftz(k2[9], vn2_3, S2[57]);
                S2[58] = fma_f32x2_rn_ftz(k2[10], vn2_3, S2[58]);
                S2[59] = fma_f32x2_rn_ftz(k2[11], vn2_3, S2[59]);
                S2[60] = fma_f32x2_rn_ftz(k2[12], vn2_3, S2[60]);
                S2[61] = fma_f32x2_rn_ftz(k2[13], vn2_3, S2[61]);
                S2[62] = fma_f32x2_rn_ftz(k2[14], vn2_3, S2[62]);
                S2[63] = fma_f32x2_rn_ftz(k2[15], vn2_3, S2[63]);
#endif
                unsigned int qbase = sQ_addr + (unsigned int)(t_1 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(qbase));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(qbase + 64));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(qbase + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(qbase + 192));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 3]))
                    : "r"(qbase + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 3]))
                    : "r"(qbase + 320));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 3]))
                    : "r"(qbase + 384));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 3]))
                    : "r"(qbase + 448));
#if __CUDA_ARCH__ == 900
                float acc0_x_3 = 0.0f;
                float acc0_y_3 = 0.0f;
                float acc1_x_3 = 0.0f;
                float acc1_y_3 = 0.0f;
                float _fma_319;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_319) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x_3));
                acc0_x_3 = _fma_319;
                float _fma_320;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_320) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y_3));
                acc0_y_3 = _fma_320;
                float _fma_321;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_321) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x_3));
                acc1_x_3 = _fma_321;
                float _fma_322;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_322) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y_3));
                acc1_y_3 = _fma_322;
                float _fma_323;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_323) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x_3));
                acc0_x_3 = _fma_323;
                float _fma_324;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_324) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y_3));
                acc0_y_3 = _fma_324;
                float _fma_325;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_325) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x_3));
                acc1_x_3 = _fma_325;
                float _fma_326;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_326) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y_3));
                acc1_y_3 = _fma_326;
                float _fma_327;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_327) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x_3));
                acc0_x_3 = _fma_327;
                float _fma_328;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_328) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y_3));
                acc0_y_3 = _fma_328;
                float _fma_329;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_329) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x_3));
                acc1_x_3 = _fma_329;
                float _fma_330;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_330) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y_3));
                acc1_y_3 = _fma_330;
                float _fma_331;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_331) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x_3));
                acc0_x_3 = _fma_331;
                float _fma_332;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_332) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y_3));
                acc0_y_3 = _fma_332;
                float _fma_333;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_333) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x_3));
                acc1_x_3 = _fma_333;
                float _fma_334;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_334) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y_3));
                acc1_y_3 = _fma_334;
                float _fma_335;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_335) : "f"(S[16]), "f"(k_regs[16]), "f"(acc0_x_3));
                acc0_x_3 = _fma_335;
                float _fma_336;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_336) : "f"(S[17]), "f"(k_regs[17]), "f"(acc0_y_3));
                acc0_y_3 = _fma_336;
                float _fma_337;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_337) : "f"(S[18]), "f"(k_regs[18]), "f"(acc1_x_3));
                acc1_x_3 = _fma_337;
                float _fma_338;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_338) : "f"(S[19]), "f"(k_regs[19]), "f"(acc1_y_3));
                acc1_y_3 = _fma_338;
                float _fma_339;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_339) : "f"(S[20]), "f"(k_regs[20]), "f"(acc0_x_3));
                acc0_x_3 = _fma_339;
                float _fma_340;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_340) : "f"(S[21]), "f"(k_regs[21]), "f"(acc0_y_3));
                acc0_y_3 = _fma_340;
                float _fma_341;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_341) : "f"(S[22]), "f"(k_regs[22]), "f"(acc1_x_3));
                acc1_x_3 = _fma_341;
                float _fma_342;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_342) : "f"(S[23]), "f"(k_regs[23]), "f"(acc1_y_3));
                acc1_y_3 = _fma_342;
                float _fma_343;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_343) : "f"(S[24]), "f"(k_regs[24]), "f"(acc0_x_3));
                acc0_x_3 = _fma_343;
                float _fma_344;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_344) : "f"(S[25]), "f"(k_regs[25]), "f"(acc0_y_3));
                acc0_y_3 = _fma_344;
                float _fma_345;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_345) : "f"(S[26]), "f"(k_regs[26]), "f"(acc1_x_3));
                acc1_x_3 = _fma_345;
                float _fma_346;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_346) : "f"(S[27]), "f"(k_regs[27]), "f"(acc1_y_3));
                acc1_y_3 = _fma_346;
                float _fma_347;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_347) : "f"(S[28]), "f"(k_regs[28]), "f"(acc0_x_3));
                acc0_x_3 = _fma_347;
                float _fma_348;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_348) : "f"(S[29]), "f"(k_regs[29]), "f"(acc0_y_3));
                acc0_y_3 = _fma_348;
                float _fma_349;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_349) : "f"(S[30]), "f"(k_regs[30]), "f"(acc1_x_3));
                acc1_x_3 = _fma_349;
                float _fma_350;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_350) : "f"(S[31]), "f"(k_regs[31]), "f"(acc1_y_3));
                acc1_y_3 = _fma_350;
                float _add_351;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_351) : "f"(acc0_x_3), "f"(acc1_x_3));
                float _add_352;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_352) : "f"(acc0_y_3), "f"(acc1_y_3));
                float dot_3 = _add_351 + _add_352;
                float _shfl_xor_sync_353 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 1);
                dot_3 = dot_3 + _shfl_xor_sync_353;
                float _shfl_xor_sync_354 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 2);
                dot_3 = dot_3 + _shfl_xor_sync_354;
#else
                k2[0] = make_float2(k_regs[0], k_regs[1]);
                k2[1] = make_float2(k_regs[2], k_regs[3]);
                k2[2] = make_float2(k_regs[4], k_regs[5]);
                k2[3] = make_float2(k_regs[6], k_regs[7]);
                k2[4] = make_float2(k_regs[8], k_regs[9]);
                k2[5] = make_float2(k_regs[10], k_regs[11]);
                k2[6] = make_float2(k_regs[12], k_regs[13]);
                k2[7] = make_float2(k_regs[14], k_regs[15]);
                k2[8] = make_float2(k_regs[16], k_regs[17]);
                k2[9] = make_float2(k_regs[18], k_regs[19]);
                k2[10] = make_float2(k_regs[20], k_regs[21]);
                k2[11] = make_float2(k_regs[22], k_regs[23]);
                k2[12] = make_float2(k_regs[24], k_regs[25]);
                k2[13] = make_float2(k_regs[26], k_regs[27]);
                k2[14] = make_float2(k_regs[28], k_regs[29]);
                k2[15] = make_float2(k_regs[30], k_regs[31]);
                float2 acc0_3 = make_float2(0.0f, 0.0f);
                acc0_3 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[8], k2[8], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[9], k2[9], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[10], k2[10], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[11], k2[11], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[12], k2[12], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[13], k2[13], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[14], k2[14], acc0_3);
                acc0_3 = fma_f32x2_rn_ftz(S2[15], k2[15], acc0_3);
                float dot_3 = acc0_3.x + acc0_3.y;
                float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 1);
                dot_3 = dot_3 + _shfl_xor_sync_51;
                float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 2);
                dot_3 = dot_3 + _shfl_xor_sync_52;
#endif
                o4[0] = dot_3;
#if __CUDA_ARCH__ == 900
                float acc0_x_4 = 0.0f;
                float acc0_y_4 = 0.0f;
                float acc1_x_4 = 0.0f;
                float acc1_y_4 = 0.0f;
                float _fma_355;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_355) : "f"(S[32]), "f"(k_regs[0]), "f"(acc0_x_4));
                acc0_x_4 = _fma_355;
                float _fma_356;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_356) : "f"(S[33]), "f"(k_regs[1]), "f"(acc0_y_4));
                acc0_y_4 = _fma_356;
                float _fma_357;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_357) : "f"(S[34]), "f"(k_regs[2]), "f"(acc1_x_4));
                acc1_x_4 = _fma_357;
                float _fma_358;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_358) : "f"(S[35]), "f"(k_regs[3]), "f"(acc1_y_4));
                acc1_y_4 = _fma_358;
                float _fma_359;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_359) : "f"(S[36]), "f"(k_regs[4]), "f"(acc0_x_4));
                acc0_x_4 = _fma_359;
                float _fma_360;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_360) : "f"(S[37]), "f"(k_regs[5]), "f"(acc0_y_4));
                acc0_y_4 = _fma_360;
                float _fma_361;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_361) : "f"(S[38]), "f"(k_regs[6]), "f"(acc1_x_4));
                acc1_x_4 = _fma_361;
                float _fma_362;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_362) : "f"(S[39]), "f"(k_regs[7]), "f"(acc1_y_4));
                acc1_y_4 = _fma_362;
                float _fma_363;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_363) : "f"(S[40]), "f"(k_regs[8]), "f"(acc0_x_4));
                acc0_x_4 = _fma_363;
                float _fma_364;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_364) : "f"(S[41]), "f"(k_regs[9]), "f"(acc0_y_4));
                acc0_y_4 = _fma_364;
                float _fma_365;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_365) : "f"(S[42]), "f"(k_regs[10]), "f"(acc1_x_4));
                acc1_x_4 = _fma_365;
                float _fma_366;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_366) : "f"(S[43]), "f"(k_regs[11]), "f"(acc1_y_4));
                acc1_y_4 = _fma_366;
                float _fma_367;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_367) : "f"(S[44]), "f"(k_regs[12]), "f"(acc0_x_4));
                acc0_x_4 = _fma_367;
                float _fma_368;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_368) : "f"(S[45]), "f"(k_regs[13]), "f"(acc0_y_4));
                acc0_y_4 = _fma_368;
                float _fma_369;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_369) : "f"(S[46]), "f"(k_regs[14]), "f"(acc1_x_4));
                acc1_x_4 = _fma_369;
                float _fma_370;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_370) : "f"(S[47]), "f"(k_regs[15]), "f"(acc1_y_4));
                acc1_y_4 = _fma_370;
                float _fma_371;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_371) : "f"(S[48]), "f"(k_regs[16]), "f"(acc0_x_4));
                acc0_x_4 = _fma_371;
                float _fma_372;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_372) : "f"(S[49]), "f"(k_regs[17]), "f"(acc0_y_4));
                acc0_y_4 = _fma_372;
                float _fma_373;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_373) : "f"(S[50]), "f"(k_regs[18]), "f"(acc1_x_4));
                acc1_x_4 = _fma_373;
                float _fma_374;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_374) : "f"(S[51]), "f"(k_regs[19]), "f"(acc1_y_4));
                acc1_y_4 = _fma_374;
                float _fma_375;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_375) : "f"(S[52]), "f"(k_regs[20]), "f"(acc0_x_4));
                acc0_x_4 = _fma_375;
                float _fma_376;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_376) : "f"(S[53]), "f"(k_regs[21]), "f"(acc0_y_4));
                acc0_y_4 = _fma_376;
                float _fma_377;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_377) : "f"(S[54]), "f"(k_regs[22]), "f"(acc1_x_4));
                acc1_x_4 = _fma_377;
                float _fma_378;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_378) : "f"(S[55]), "f"(k_regs[23]), "f"(acc1_y_4));
                acc1_y_4 = _fma_378;
                float _fma_379;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_379) : "f"(S[56]), "f"(k_regs[24]), "f"(acc0_x_4));
                acc0_x_4 = _fma_379;
                float _fma_380;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_380) : "f"(S[57]), "f"(k_regs[25]), "f"(acc0_y_4));
                acc0_y_4 = _fma_380;
                float _fma_381;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_381) : "f"(S[58]), "f"(k_regs[26]), "f"(acc1_x_4));
                acc1_x_4 = _fma_381;
                float _fma_382;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_382) : "f"(S[59]), "f"(k_regs[27]), "f"(acc1_y_4));
                acc1_y_4 = _fma_382;
                float _fma_383;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_383) : "f"(S[60]), "f"(k_regs[28]), "f"(acc0_x_4));
                acc0_x_4 = _fma_383;
                float _fma_384;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_384) : "f"(S[61]), "f"(k_regs[29]), "f"(acc0_y_4));
                acc0_y_4 = _fma_384;
                float _fma_385;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_385) : "f"(S[62]), "f"(k_regs[30]), "f"(acc1_x_4));
                acc1_x_4 = _fma_385;
                float _fma_386;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_386) : "f"(S[63]), "f"(k_regs[31]), "f"(acc1_y_4));
                acc1_y_4 = _fma_386;
                float _add_387;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_387) : "f"(acc0_x_4), "f"(acc1_x_4));
                float _add_388;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_388) : "f"(acc0_y_4), "f"(acc1_y_4));
                float dot_4 = _add_387 + _add_388;
                float _shfl_xor_sync_389 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 1);
                dot_4 = dot_4 + _shfl_xor_sync_389;
                float _shfl_xor_sync_390 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 2);
                dot_4 = dot_4 + _shfl_xor_sync_390;
#else
                float2 acc0_4 = make_float2(0.0f, 0.0f);
                acc0_4 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[24], k2[8], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[25], k2[9], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[26], k2[10], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[27], k2[11], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[28], k2[12], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[29], k2[13], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[30], k2[14], acc0_4);
                acc0_4 = fma_f32x2_rn_ftz(S2[31], k2[15], acc0_4);
                float dot_4 = acc0_4.x + acc0_4.y;
                float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 1);
                dot_4 = dot_4 + _shfl_xor_sync_53;
                float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 2);
                dot_4 = dot_4 + _shfl_xor_sync_54;
#endif
                o4[1] = dot_4;
#if __CUDA_ARCH__ == 900
                float acc0_x_5 = 0.0f;
                float acc0_y_5 = 0.0f;
                float acc1_x_5 = 0.0f;
                float acc1_y_5 = 0.0f;
                float _fma_391;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_391) : "f"(S[64]), "f"(k_regs[0]), "f"(acc0_x_5));
                acc0_x_5 = _fma_391;
                float _fma_392;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_392) : "f"(S[65]), "f"(k_regs[1]), "f"(acc0_y_5));
                acc0_y_5 = _fma_392;
                float _fma_393;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_393) : "f"(S[66]), "f"(k_regs[2]), "f"(acc1_x_5));
                acc1_x_5 = _fma_393;
                float _fma_394;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_394) : "f"(S[67]), "f"(k_regs[3]), "f"(acc1_y_5));
                acc1_y_5 = _fma_394;
                float _fma_395;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_395) : "f"(S[68]), "f"(k_regs[4]), "f"(acc0_x_5));
                acc0_x_5 = _fma_395;
                float _fma_396;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_396) : "f"(S[69]), "f"(k_regs[5]), "f"(acc0_y_5));
                acc0_y_5 = _fma_396;
                float _fma_397;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_397) : "f"(S[70]), "f"(k_regs[6]), "f"(acc1_x_5));
                acc1_x_5 = _fma_397;
                float _fma_398;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_398) : "f"(S[71]), "f"(k_regs[7]), "f"(acc1_y_5));
                acc1_y_5 = _fma_398;
                float _fma_399;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_399) : "f"(S[72]), "f"(k_regs[8]), "f"(acc0_x_5));
                acc0_x_5 = _fma_399;
                float _fma_400;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_400) : "f"(S[73]), "f"(k_regs[9]), "f"(acc0_y_5));
                acc0_y_5 = _fma_400;
                float _fma_401;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_401) : "f"(S[74]), "f"(k_regs[10]), "f"(acc1_x_5));
                acc1_x_5 = _fma_401;
                float _fma_402;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_402) : "f"(S[75]), "f"(k_regs[11]), "f"(acc1_y_5));
                acc1_y_5 = _fma_402;
                float _fma_403;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_403) : "f"(S[76]), "f"(k_regs[12]), "f"(acc0_x_5));
                acc0_x_5 = _fma_403;
                float _fma_404;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_404) : "f"(S[77]), "f"(k_regs[13]), "f"(acc0_y_5));
                acc0_y_5 = _fma_404;
                float _fma_405;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_405) : "f"(S[78]), "f"(k_regs[14]), "f"(acc1_x_5));
                acc1_x_5 = _fma_405;
                float _fma_406;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_406) : "f"(S[79]), "f"(k_regs[15]), "f"(acc1_y_5));
                acc1_y_5 = _fma_406;
                float _fma_407;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_407) : "f"(S[80]), "f"(k_regs[16]), "f"(acc0_x_5));
                acc0_x_5 = _fma_407;
                float _fma_408;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_408) : "f"(S[81]), "f"(k_regs[17]), "f"(acc0_y_5));
                acc0_y_5 = _fma_408;
                float _fma_409;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_409) : "f"(S[82]), "f"(k_regs[18]), "f"(acc1_x_5));
                acc1_x_5 = _fma_409;
                float _fma_410;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_410) : "f"(S[83]), "f"(k_regs[19]), "f"(acc1_y_5));
                acc1_y_5 = _fma_410;
                float _fma_411;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_411) : "f"(S[84]), "f"(k_regs[20]), "f"(acc0_x_5));
                acc0_x_5 = _fma_411;
                float _fma_412;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_412) : "f"(S[85]), "f"(k_regs[21]), "f"(acc0_y_5));
                acc0_y_5 = _fma_412;
                float _fma_413;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_413) : "f"(S[86]), "f"(k_regs[22]), "f"(acc1_x_5));
                acc1_x_5 = _fma_413;
                float _fma_414;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_414) : "f"(S[87]), "f"(k_regs[23]), "f"(acc1_y_5));
                acc1_y_5 = _fma_414;
                float _fma_415;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_415) : "f"(S[88]), "f"(k_regs[24]), "f"(acc0_x_5));
                acc0_x_5 = _fma_415;
                float _fma_416;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_416) : "f"(S[89]), "f"(k_regs[25]), "f"(acc0_y_5));
                acc0_y_5 = _fma_416;
                float _fma_417;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_417) : "f"(S[90]), "f"(k_regs[26]), "f"(acc1_x_5));
                acc1_x_5 = _fma_417;
                float _fma_418;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_418) : "f"(S[91]), "f"(k_regs[27]), "f"(acc1_y_5));
                acc1_y_5 = _fma_418;
                float _fma_419;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_419) : "f"(S[92]), "f"(k_regs[28]), "f"(acc0_x_5));
                acc0_x_5 = _fma_419;
                float _fma_420;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_420) : "f"(S[93]), "f"(k_regs[29]), "f"(acc0_y_5));
                acc0_y_5 = _fma_420;
                float _fma_421;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_421) : "f"(S[94]), "f"(k_regs[30]), "f"(acc1_x_5));
                acc1_x_5 = _fma_421;
                float _fma_422;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_422) : "f"(S[95]), "f"(k_regs[31]), "f"(acc1_y_5));
                acc1_y_5 = _fma_422;
                float _add_423;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_423) : "f"(acc0_x_5), "f"(acc1_x_5));
                float _add_424;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_424) : "f"(acc0_y_5), "f"(acc1_y_5));
                float dot_5 = _add_423 + _add_424;
                float _shfl_xor_sync_425 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 1);
                dot_5 = dot_5 + _shfl_xor_sync_425;
                float _shfl_xor_sync_426 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 2);
                dot_5 = dot_5 + _shfl_xor_sync_426;
#else
                float2 acc0_5 = make_float2(0.0f, 0.0f);
                acc0_5 = fma_f32x2_rn_ftz(S2[32], k2[0], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[33], k2[1], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[34], k2[2], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[35], k2[3], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[36], k2[4], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[37], k2[5], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[38], k2[6], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[39], k2[7], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[40], k2[8], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[41], k2[9], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[42], k2[10], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[43], k2[11], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[44], k2[12], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[45], k2[13], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[46], k2[14], acc0_5);
                acc0_5 = fma_f32x2_rn_ftz(S2[47], k2[15], acc0_5);
                float dot_5 = acc0_5.x + acc0_5.y;
                float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 1);
                dot_5 = dot_5 + _shfl_xor_sync_55;
                float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 2);
                dot_5 = dot_5 + _shfl_xor_sync_56;
#endif
                o4[2] = dot_5;
#if __CUDA_ARCH__ == 900
                float acc0_x_6 = 0.0f;
                float acc0_y_6 = 0.0f;
                float acc1_x_6 = 0.0f;
                float acc1_y_6 = 0.0f;
                float _fma_427;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_427) : "f"(S[96]), "f"(k_regs[0]), "f"(acc0_x_6));
                acc0_x_6 = _fma_427;
                float _fma_428;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_428) : "f"(S[97]), "f"(k_regs[1]), "f"(acc0_y_6));
                acc0_y_6 = _fma_428;
                float _fma_429;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_429) : "f"(S[98]), "f"(k_regs[2]), "f"(acc1_x_6));
                acc1_x_6 = _fma_429;
                float _fma_430;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_430) : "f"(S[99]), "f"(k_regs[3]), "f"(acc1_y_6));
                acc1_y_6 = _fma_430;
                float _fma_431;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_431) : "f"(S[100]), "f"(k_regs[4]), "f"(acc0_x_6));
                acc0_x_6 = _fma_431;
                float _fma_432;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_432) : "f"(S[101]), "f"(k_regs[5]), "f"(acc0_y_6));
                acc0_y_6 = _fma_432;
                float _fma_433;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_433) : "f"(S[102]), "f"(k_regs[6]), "f"(acc1_x_6));
                acc1_x_6 = _fma_433;
                float _fma_434;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_434) : "f"(S[103]), "f"(k_regs[7]), "f"(acc1_y_6));
                acc1_y_6 = _fma_434;
                float _fma_435;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_435) : "f"(S[104]), "f"(k_regs[8]), "f"(acc0_x_6));
                acc0_x_6 = _fma_435;
                float _fma_436;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_436) : "f"(S[105]), "f"(k_regs[9]), "f"(acc0_y_6));
                acc0_y_6 = _fma_436;
                float _fma_437;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_437) : "f"(S[106]), "f"(k_regs[10]), "f"(acc1_x_6));
                acc1_x_6 = _fma_437;
                float _fma_438;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_438) : "f"(S[107]), "f"(k_regs[11]), "f"(acc1_y_6));
                acc1_y_6 = _fma_438;
                float _fma_439;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_439) : "f"(S[108]), "f"(k_regs[12]), "f"(acc0_x_6));
                acc0_x_6 = _fma_439;
                float _fma_440;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_440) : "f"(S[109]), "f"(k_regs[13]), "f"(acc0_y_6));
                acc0_y_6 = _fma_440;
                float _fma_441;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_441) : "f"(S[110]), "f"(k_regs[14]), "f"(acc1_x_6));
                acc1_x_6 = _fma_441;
                float _fma_442;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_442) : "f"(S[111]), "f"(k_regs[15]), "f"(acc1_y_6));
                acc1_y_6 = _fma_442;
                float _fma_443;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_443) : "f"(S[112]), "f"(k_regs[16]), "f"(acc0_x_6));
                acc0_x_6 = _fma_443;
                float _fma_444;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_444) : "f"(S[113]), "f"(k_regs[17]), "f"(acc0_y_6));
                acc0_y_6 = _fma_444;
                float _fma_445;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_445) : "f"(S[114]), "f"(k_regs[18]), "f"(acc1_x_6));
                acc1_x_6 = _fma_445;
                float _fma_446;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_446) : "f"(S[115]), "f"(k_regs[19]), "f"(acc1_y_6));
                acc1_y_6 = _fma_446;
                float _fma_447;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_447) : "f"(S[116]), "f"(k_regs[20]), "f"(acc0_x_6));
                acc0_x_6 = _fma_447;
                float _fma_448;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_448) : "f"(S[117]), "f"(k_regs[21]), "f"(acc0_y_6));
                acc0_y_6 = _fma_448;
                float _fma_449;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_449) : "f"(S[118]), "f"(k_regs[22]), "f"(acc1_x_6));
                acc1_x_6 = _fma_449;
                float _fma_450;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_450) : "f"(S[119]), "f"(k_regs[23]), "f"(acc1_y_6));
                acc1_y_6 = _fma_450;
                float _fma_451;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_451) : "f"(S[120]), "f"(k_regs[24]), "f"(acc0_x_6));
                acc0_x_6 = _fma_451;
                float _fma_452;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_452) : "f"(S[121]), "f"(k_regs[25]), "f"(acc0_y_6));
                acc0_y_6 = _fma_452;
                float _fma_453;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_453) : "f"(S[122]), "f"(k_regs[26]), "f"(acc1_x_6));
                acc1_x_6 = _fma_453;
                float _fma_454;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_454) : "f"(S[123]), "f"(k_regs[27]), "f"(acc1_y_6));
                acc1_y_6 = _fma_454;
                float _fma_455;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_455) : "f"(S[124]), "f"(k_regs[28]), "f"(acc0_x_6));
                acc0_x_6 = _fma_455;
                float _fma_456;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_456) : "f"(S[125]), "f"(k_regs[29]), "f"(acc0_y_6));
                acc0_y_6 = _fma_456;
                float _fma_457;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_457) : "f"(S[126]), "f"(k_regs[30]), "f"(acc1_x_6));
                acc1_x_6 = _fma_457;
                float _fma_458;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_458) : "f"(S[127]), "f"(k_regs[31]), "f"(acc1_y_6));
                acc1_y_6 = _fma_458;
                float _add_459;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_459) : "f"(acc0_x_6), "f"(acc1_x_6));
                float _add_460;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_460) : "f"(acc0_y_6), "f"(acc1_y_6));
                float dot_6 = _add_459 + _add_460;
                float _shfl_xor_sync_461 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 1);
                dot_6 = dot_6 + _shfl_xor_sync_461;
                float _shfl_xor_sync_462 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 2);
                dot_6 = dot_6 + _shfl_xor_sync_462;
#else
                float2 acc0_6 = make_float2(0.0f, 0.0f);
                acc0_6 = fma_f32x2_rn_ftz(S2[48], k2[0], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[49], k2[1], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[50], k2[2], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[51], k2[3], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[52], k2[4], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[53], k2[5], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[54], k2[6], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[55], k2[7], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[56], k2[8], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[57], k2[9], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[58], k2[10], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[59], k2[11], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[60], k2[12], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[61], k2[13], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[62], k2[14], acc0_6);
                acc0_6 = fma_f32x2_rn_ftz(S2[63], k2[15], acc0_6);
                float dot_6 = acc0_6.x + acc0_6.y;
                float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 1);
                dot_6 = dot_6 + _shfl_xor_sync_57;
                float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 2);
                dot_6 = dot_6 + _shfl_xor_sync_58;
#endif
                o4[3] = dot_6;
                if (u == 0) {
                    long long out_index = (long long)n * out_stride_p0 + (long long)t_1 * out_stride_p1 + (long long)h * out_stride_p2;
                    alignas(8) unsigned int packed[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 0], o4[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 2], o4[_lp*2+1 + 2]));
                        packed[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int2*>(out + (out_index + (long long)row0))[0] = reinterpret_cast<int2*>(packed)[0];
                }
                int ssm_slot = sSsm[t_1];
                int snap_valid = ((use_ssm_state_indices != 0 && ssm_slot >= 0 && state_pool_size > (long long)ssm_slot) ? 1 : 0);
                int safe_slot = ((snap_valid != 0) ? ssm_slot : 0);
                long long snap_base = (long long)safe_slot * state_stride_p0 + head_rows_off;
#if __CUDA_ARCH__ == 900
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base])), "f"(S[0]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 1ll])), "f"(S[1]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll])), "f"(S[2]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll + 1ll])), "f"(S[3]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 16ll])), "f"(S[4]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 16ll + 1ll])), "f"(S[5]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 18ll])), "f"(S[6]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 18ll + 1ll])), "f"(S[7]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 32ll])), "f"(S[8]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 32ll + 1ll])), "f"(S[9]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 34ll])), "f"(S[10]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 34ll + 1ll])), "f"(S[11]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 48ll])), "f"(S[12]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 48ll + 1ll])), "f"(S[13]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 50ll])), "f"(S[14]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 50ll + 1ll])), "f"(S[15]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 64ll])), "f"(S[16]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 64ll + 1ll])), "f"(S[17]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 66ll])), "f"(S[18]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 66ll + 1ll])), "f"(S[19]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 80ll])), "f"(S[20]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 80ll + 1ll])), "f"(S[21]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 82ll])), "f"(S[22]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 82ll + 1ll])), "f"(S[23]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 96ll])), "f"(S[24]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 96ll + 1ll])), "f"(S[25]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 98ll])), "f"(S[26]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 98ll + 1ll])), "f"(S[27]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 112ll])), "f"(S[28]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 112ll + 1ll])), "f"(S[29]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 114ll])), "f"(S[30]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 114ll + 1ll])), "f"(S[31]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2])), "f"(S[32]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 1ll])), "f"(S[33]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 2ll])), "f"(S[34]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 2ll + 1ll])), "f"(S[35]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 16ll])), "f"(S[36]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 16ll + 1ll])), "f"(S[37]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 18ll])), "f"(S[38]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 18ll + 1ll])), "f"(S[39]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 32ll])), "f"(S[40]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 32ll + 1ll])), "f"(S[41]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 34ll])), "f"(S[42]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 34ll + 1ll])), "f"(S[43]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 48ll])), "f"(S[44]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 48ll + 1ll])), "f"(S[45]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 50ll])), "f"(S[46]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 50ll + 1ll])), "f"(S[47]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 64ll])), "f"(S[48]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 64ll + 1ll])), "f"(S[49]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 66ll])), "f"(S[50]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 66ll + 1ll])), "f"(S[51]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 80ll])), "f"(S[52]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 80ll + 1ll])), "f"(S[53]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 82ll])), "f"(S[54]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 82ll + 1ll])), "f"(S[55]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 96ll])), "f"(S[56]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 96ll + 1ll])), "f"(S[57]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 98ll])), "f"(S[58]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 98ll + 1ll])), "f"(S[59]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 112ll])), "f"(S[60]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 112ll + 1ll])), "f"(S[61]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 114ll])), "f"(S[62]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 114ll + 1ll])), "f"(S[63]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2])), "f"(S[64]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 1ll])), "f"(S[65]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 2ll])), "f"(S[66]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 2ll + 1ll])), "f"(S[67]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 16ll])), "f"(S[68]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 16ll + 1ll])), "f"(S[69]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 18ll])), "f"(S[70]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 18ll + 1ll])), "f"(S[71]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 32ll])), "f"(S[72]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 32ll + 1ll])), "f"(S[73]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 34ll])), "f"(S[74]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 34ll + 1ll])), "f"(S[75]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 48ll])), "f"(S[76]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 48ll + 1ll])), "f"(S[77]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 50ll])), "f"(S[78]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 50ll + 1ll])), "f"(S[79]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 64ll])), "f"(S[80]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 64ll + 1ll])), "f"(S[81]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 66ll])), "f"(S[82]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 66ll + 1ll])), "f"(S[83]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 80ll])), "f"(S[84]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 80ll + 1ll])), "f"(S[85]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 82ll])), "f"(S[86]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 82ll + 1ll])), "f"(S[87]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 96ll])), "f"(S[88]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 96ll + 1ll])), "f"(S[89]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 98ll])), "f"(S[90]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 98ll + 1ll])), "f"(S[91]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 112ll])), "f"(S[92]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 112ll + 1ll])), "f"(S[93]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 114ll])), "f"(S[94]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 114ll + 1ll])), "f"(S[95]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2])), "f"(S[96]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 1ll])), "f"(S[97]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 2ll])), "f"(S[98]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 2ll + 1ll])), "f"(S[99]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 16ll])), "f"(S[100]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 16ll + 1ll])), "f"(S[101]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 18ll])), "f"(S[102]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 18ll + 1ll])), "f"(S[103]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 32ll])), "f"(S[104]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 32ll + 1ll])), "f"(S[105]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 34ll])), "f"(S[106]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 34ll + 1ll])), "f"(S[107]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 48ll])), "f"(S[108]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 48ll + 1ll])), "f"(S[109]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 50ll])), "f"(S[110]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 50ll + 1ll])), "f"(S[111]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 64ll])), "f"(S[112]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 64ll + 1ll])), "f"(S[113]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 66ll])), "f"(S[114]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 66ll + 1ll])), "f"(S[115]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 80ll])), "f"(S[116]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 80ll + 1ll])), "f"(S[117]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 82ll])), "f"(S[118]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 82ll + 1ll])), "f"(S[119]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 96ll])), "f"(S[120]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 96ll + 1ll])), "f"(S[121]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 98ll])), "f"(S[122]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 98ll + 1ll])), "f"(S[123]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 112ll])), "f"(S[124]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 112ll + 1ll])), "f"(S[125]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 114ll])), "f"(S[126]), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 114ll + 1ll])), "f"(S[127]), "r"((unsigned int)(snap_valid != 0)) : "memory");
#else
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base])), "f"(S2[0].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 1ll])), "f"(S2[0].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll])), "f"(S2[1].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll + 1ll])), "f"(S2[1].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 16ll])), "f"(S2[2].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 16ll + 1ll])), "f"(S2[2].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 18ll])), "f"(S2[3].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 18ll + 1ll])), "f"(S2[3].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 32ll])), "f"(S2[4].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 32ll + 1ll])), "f"(S2[4].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 34ll])), "f"(S2[5].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 34ll + 1ll])), "f"(S2[5].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 48ll])), "f"(S2[6].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 48ll + 1ll])), "f"(S2[6].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 50ll])), "f"(S2[7].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 50ll + 1ll])), "f"(S2[7].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 64ll])), "f"(S2[8].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 64ll + 1ll])), "f"(S2[8].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 66ll])), "f"(S2[9].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 66ll + 1ll])), "f"(S2[9].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 80ll])), "f"(S2[10].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 80ll + 1ll])), "f"(S2[10].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 82ll])), "f"(S2[11].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 82ll + 1ll])), "f"(S2[11].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 96ll])), "f"(S2[12].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 96ll + 1ll])), "f"(S2[12].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 98ll])), "f"(S2[13].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 98ll + 1ll])), "f"(S2[13].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 112ll])), "f"(S2[14].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 112ll + 1ll])), "f"(S2[14].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 114ll])), "f"(S2[15].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 114ll + 1ll])), "f"(S2[15].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2])), "f"(S2[16].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 1ll])), "f"(S2[16].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 2ll])), "f"(S2[17].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 2ll + 1ll])), "f"(S2[17].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 16ll])), "f"(S2[18].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 16ll + 1ll])), "f"(S2[18].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 18ll])), "f"(S2[19].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 18ll + 1ll])), "f"(S2[19].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 32ll])), "f"(S2[20].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 32ll + 1ll])), "f"(S2[20].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 34ll])), "f"(S2[21].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 34ll + 1ll])), "f"(S2[21].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 48ll])), "f"(S2[22].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 48ll + 1ll])), "f"(S2[22].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 50ll])), "f"(S2[23].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 50ll + 1ll])), "f"(S2[23].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 64ll])), "f"(S2[24].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 64ll + 1ll])), "f"(S2[24].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 66ll])), "f"(S2[25].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 66ll + 1ll])), "f"(S2[25].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 80ll])), "f"(S2[26].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 80ll + 1ll])), "f"(S2[26].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 82ll])), "f"(S2[27].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 82ll + 1ll])), "f"(S2[27].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 96ll])), "f"(S2[28].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 96ll + 1ll])), "f"(S2[28].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 98ll])), "f"(S2[29].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 98ll + 1ll])), "f"(S2[29].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 112ll])), "f"(S2[30].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 112ll + 1ll])), "f"(S2[30].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 114ll])), "f"(S2[31].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + state_stride_p2 + 114ll + 1ll])), "f"(S2[31].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2])), "f"(S2[32].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 1ll])), "f"(S2[32].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 2ll])), "f"(S2[33].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 2ll + 1ll])), "f"(S2[33].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 16ll])), "f"(S2[34].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 16ll + 1ll])), "f"(S2[34].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 18ll])), "f"(S2[35].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 18ll + 1ll])), "f"(S2[35].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 32ll])), "f"(S2[36].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 32ll + 1ll])), "f"(S2[36].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 34ll])), "f"(S2[37].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 34ll + 1ll])), "f"(S2[37].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 48ll])), "f"(S2[38].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 48ll + 1ll])), "f"(S2[38].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 50ll])), "f"(S2[39].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 50ll + 1ll])), "f"(S2[39].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 64ll])), "f"(S2[40].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 64ll + 1ll])), "f"(S2[40].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 66ll])), "f"(S2[41].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 66ll + 1ll])), "f"(S2[41].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 80ll])), "f"(S2[42].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 80ll + 1ll])), "f"(S2[42].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 82ll])), "f"(S2[43].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 82ll + 1ll])), "f"(S2[43].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 96ll])), "f"(S2[44].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 96ll + 1ll])), "f"(S2[44].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 98ll])), "f"(S2[45].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 98ll + 1ll])), "f"(S2[45].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 112ll])), "f"(S2[46].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 112ll + 1ll])), "f"(S2[46].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 114ll])), "f"(S2[47].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 2ll * state_stride_p2 + 114ll + 1ll])), "f"(S2[47].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2])), "f"(S2[48].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 1ll])), "f"(S2[48].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 2ll])), "f"(S2[49].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 2ll + 1ll])), "f"(S2[49].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 16ll])), "f"(S2[50].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 16ll + 1ll])), "f"(S2[50].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 18ll])), "f"(S2[51].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 18ll + 1ll])), "f"(S2[51].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 32ll])), "f"(S2[52].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 32ll + 1ll])), "f"(S2[52].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 34ll])), "f"(S2[53].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 34ll + 1ll])), "f"(S2[53].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 48ll])), "f"(S2[54].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 48ll + 1ll])), "f"(S2[54].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 50ll])), "f"(S2[55].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 50ll + 1ll])), "f"(S2[55].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 64ll])), "f"(S2[56].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 64ll + 1ll])), "f"(S2[56].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 66ll])), "f"(S2[57].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 66ll + 1ll])), "f"(S2[57].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 80ll])), "f"(S2[58].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 80ll + 1ll])), "f"(S2[58].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 82ll])), "f"(S2[59].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 82ll + 1ll])), "f"(S2[59].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 96ll])), "f"(S2[60].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 96ll + 1ll])), "f"(S2[60].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 98ll])), "f"(S2[61].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 98ll + 1ll])), "f"(S2[61].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 112ll])), "f"(S2[62].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 112ll + 1ll])), "f"(S2[62].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 114ll])), "f"(S2[63].x), "r"((unsigned int)(snap_valid != 0)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(&state[snap_base + 3ll * state_stride_p2 + 114ll + 1ll])), "f"(S2[63].y), "r"((unsigned int)(snap_valid != 0)) : "memory");
#endif
            }
        }
        if (use_ssm_state_indices == 0) {
            #pragma unroll 1
            for (int t_2 = 0; t_2 < num_tokens; t_2++) {
                float alpha_1 = sAlpha[t_2];
#if __CUDA_ARCH__ == 900
                S[0] = mul_f32_rn_ftz(S[0], alpha_1);
                S[1] = mul_f32_rn_ftz(S[1], alpha_1);
                S[2] = mul_f32_rn_ftz(S[2], alpha_1);
                S[3] = mul_f32_rn_ftz(S[3], alpha_1);
                S[4] = mul_f32_rn_ftz(S[4], alpha_1);
                S[5] = mul_f32_rn_ftz(S[5], alpha_1);
                S[6] = mul_f32_rn_ftz(S[6], alpha_1);
                S[7] = mul_f32_rn_ftz(S[7], alpha_1);
                S[8] = mul_f32_rn_ftz(S[8], alpha_1);
                S[9] = mul_f32_rn_ftz(S[9], alpha_1);
                S[10] = mul_f32_rn_ftz(S[10], alpha_1);
                S[11] = mul_f32_rn_ftz(S[11], alpha_1);
                S[12] = mul_f32_rn_ftz(S[12], alpha_1);
                S[13] = mul_f32_rn_ftz(S[13], alpha_1);
                S[14] = mul_f32_rn_ftz(S[14], alpha_1);
                S[15] = mul_f32_rn_ftz(S[15], alpha_1);
                S[16] = mul_f32_rn_ftz(S[16], alpha_1);
                S[17] = mul_f32_rn_ftz(S[17], alpha_1);
                S[18] = mul_f32_rn_ftz(S[18], alpha_1);
                S[19] = mul_f32_rn_ftz(S[19], alpha_1);
                S[20] = mul_f32_rn_ftz(S[20], alpha_1);
                S[21] = mul_f32_rn_ftz(S[21], alpha_1);
                S[22] = mul_f32_rn_ftz(S[22], alpha_1);
                S[23] = mul_f32_rn_ftz(S[23], alpha_1);
                S[24] = mul_f32_rn_ftz(S[24], alpha_1);
                S[25] = mul_f32_rn_ftz(S[25], alpha_1);
                S[26] = mul_f32_rn_ftz(S[26], alpha_1);
                S[27] = mul_f32_rn_ftz(S[27], alpha_1);
                S[28] = mul_f32_rn_ftz(S[28], alpha_1);
                S[29] = mul_f32_rn_ftz(S[29], alpha_1);
                S[30] = mul_f32_rn_ftz(S[30], alpha_1);
                S[31] = mul_f32_rn_ftz(S[31], alpha_1);
                S[32] = mul_f32_rn_ftz(S[32], alpha_1);
                S[33] = mul_f32_rn_ftz(S[33], alpha_1);
                S[34] = mul_f32_rn_ftz(S[34], alpha_1);
                S[35] = mul_f32_rn_ftz(S[35], alpha_1);
                S[36] = mul_f32_rn_ftz(S[36], alpha_1);
                S[37] = mul_f32_rn_ftz(S[37], alpha_1);
                S[38] = mul_f32_rn_ftz(S[38], alpha_1);
                S[39] = mul_f32_rn_ftz(S[39], alpha_1);
                S[40] = mul_f32_rn_ftz(S[40], alpha_1);
                S[41] = mul_f32_rn_ftz(S[41], alpha_1);
                S[42] = mul_f32_rn_ftz(S[42], alpha_1);
                S[43] = mul_f32_rn_ftz(S[43], alpha_1);
                S[44] = mul_f32_rn_ftz(S[44], alpha_1);
                S[45] = mul_f32_rn_ftz(S[45], alpha_1);
                S[46] = mul_f32_rn_ftz(S[46], alpha_1);
                S[47] = mul_f32_rn_ftz(S[47], alpha_1);
                S[48] = mul_f32_rn_ftz(S[48], alpha_1);
                S[49] = mul_f32_rn_ftz(S[49], alpha_1);
                S[50] = mul_f32_rn_ftz(S[50], alpha_1);
                S[51] = mul_f32_rn_ftz(S[51], alpha_1);
                S[52] = mul_f32_rn_ftz(S[52], alpha_1);
                S[53] = mul_f32_rn_ftz(S[53], alpha_1);
                S[54] = mul_f32_rn_ftz(S[54], alpha_1);
                S[55] = mul_f32_rn_ftz(S[55], alpha_1);
                S[56] = mul_f32_rn_ftz(S[56], alpha_1);
                S[57] = mul_f32_rn_ftz(S[57], alpha_1);
                S[58] = mul_f32_rn_ftz(S[58], alpha_1);
                S[59] = mul_f32_rn_ftz(S[59], alpha_1);
                S[60] = mul_f32_rn_ftz(S[60], alpha_1);
                S[61] = mul_f32_rn_ftz(S[61], alpha_1);
                S[62] = mul_f32_rn_ftz(S[62], alpha_1);
                S[63] = mul_f32_rn_ftz(S[63], alpha_1);
                S[64] = mul_f32_rn_ftz(S[64], alpha_1);
                S[65] = mul_f32_rn_ftz(S[65], alpha_1);
                S[66] = mul_f32_rn_ftz(S[66], alpha_1);
                S[67] = mul_f32_rn_ftz(S[67], alpha_1);
                S[68] = mul_f32_rn_ftz(S[68], alpha_1);
                S[69] = mul_f32_rn_ftz(S[69], alpha_1);
                S[70] = mul_f32_rn_ftz(S[70], alpha_1);
                S[71] = mul_f32_rn_ftz(S[71], alpha_1);
                S[72] = mul_f32_rn_ftz(S[72], alpha_1);
                S[73] = mul_f32_rn_ftz(S[73], alpha_1);
                S[74] = mul_f32_rn_ftz(S[74], alpha_1);
                S[75] = mul_f32_rn_ftz(S[75], alpha_1);
                S[76] = mul_f32_rn_ftz(S[76], alpha_1);
                S[77] = mul_f32_rn_ftz(S[77], alpha_1);
                S[78] = mul_f32_rn_ftz(S[78], alpha_1);
                S[79] = mul_f32_rn_ftz(S[79], alpha_1);
                S[80] = mul_f32_rn_ftz(S[80], alpha_1);
                S[81] = mul_f32_rn_ftz(S[81], alpha_1);
                S[82] = mul_f32_rn_ftz(S[82], alpha_1);
                S[83] = mul_f32_rn_ftz(S[83], alpha_1);
                S[84] = mul_f32_rn_ftz(S[84], alpha_1);
                S[85] = mul_f32_rn_ftz(S[85], alpha_1);
                S[86] = mul_f32_rn_ftz(S[86], alpha_1);
                S[87] = mul_f32_rn_ftz(S[87], alpha_1);
                S[88] = mul_f32_rn_ftz(S[88], alpha_1);
                S[89] = mul_f32_rn_ftz(S[89], alpha_1);
                S[90] = mul_f32_rn_ftz(S[90], alpha_1);
                S[91] = mul_f32_rn_ftz(S[91], alpha_1);
                S[92] = mul_f32_rn_ftz(S[92], alpha_1);
                S[93] = mul_f32_rn_ftz(S[93], alpha_1);
                S[94] = mul_f32_rn_ftz(S[94], alpha_1);
                S[95] = mul_f32_rn_ftz(S[95], alpha_1);
                S[96] = mul_f32_rn_ftz(S[96], alpha_1);
                S[97] = mul_f32_rn_ftz(S[97], alpha_1);
                S[98] = mul_f32_rn_ftz(S[98], alpha_1);
                S[99] = mul_f32_rn_ftz(S[99], alpha_1);
                S[100] = mul_f32_rn_ftz(S[100], alpha_1);
                S[101] = mul_f32_rn_ftz(S[101], alpha_1);
                S[102] = mul_f32_rn_ftz(S[102], alpha_1);
                S[103] = mul_f32_rn_ftz(S[103], alpha_1);
                S[104] = mul_f32_rn_ftz(S[104], alpha_1);
                S[105] = mul_f32_rn_ftz(S[105], alpha_1);
                S[106] = mul_f32_rn_ftz(S[106], alpha_1);
                S[107] = mul_f32_rn_ftz(S[107], alpha_1);
                S[108] = mul_f32_rn_ftz(S[108], alpha_1);
                S[109] = mul_f32_rn_ftz(S[109], alpha_1);
                S[110] = mul_f32_rn_ftz(S[110], alpha_1);
                S[111] = mul_f32_rn_ftz(S[111], alpha_1);
                S[112] = mul_f32_rn_ftz(S[112], alpha_1);
                S[113] = mul_f32_rn_ftz(S[113], alpha_1);
                S[114] = mul_f32_rn_ftz(S[114], alpha_1);
                S[115] = mul_f32_rn_ftz(S[115], alpha_1);
                S[116] = mul_f32_rn_ftz(S[116], alpha_1);
                S[117] = mul_f32_rn_ftz(S[117], alpha_1);
                S[118] = mul_f32_rn_ftz(S[118], alpha_1);
                S[119] = mul_f32_rn_ftz(S[119], alpha_1);
                S[120] = mul_f32_rn_ftz(S[120], alpha_1);
                S[121] = mul_f32_rn_ftz(S[121], alpha_1);
                S[122] = mul_f32_rn_ftz(S[122], alpha_1);
                S[123] = mul_f32_rn_ftz(S[123], alpha_1);
                S[124] = mul_f32_rn_ftz(S[124], alpha_1);
                S[125] = mul_f32_rn_ftz(S[125], alpha_1);
                S[126] = mul_f32_rn_ftz(S[126], alpha_1);
                S[127] = mul_f32_rn_ftz(S[127], alpha_1);
#else
                float2 alpha2_1 = make_float2(alpha_1, alpha_1);
                S2[0] = mul_f32x2(S2[0], alpha2_1);
                S2[1] = mul_f32x2(S2[1], alpha2_1);
                S2[2] = mul_f32x2(S2[2], alpha2_1);
                S2[3] = mul_f32x2(S2[3], alpha2_1);
                S2[4] = mul_f32x2(S2[4], alpha2_1);
                S2[5] = mul_f32x2(S2[5], alpha2_1);
                S2[6] = mul_f32x2(S2[6], alpha2_1);
                S2[7] = mul_f32x2(S2[7], alpha2_1);
                S2[8] = mul_f32x2(S2[8], alpha2_1);
                S2[9] = mul_f32x2(S2[9], alpha2_1);
                S2[10] = mul_f32x2(S2[10], alpha2_1);
                S2[11] = mul_f32x2(S2[11], alpha2_1);
                S2[12] = mul_f32x2(S2[12], alpha2_1);
                S2[13] = mul_f32x2(S2[13], alpha2_1);
                S2[14] = mul_f32x2(S2[14], alpha2_1);
                S2[15] = mul_f32x2(S2[15], alpha2_1);
                S2[16] = mul_f32x2(S2[16], alpha2_1);
                S2[17] = mul_f32x2(S2[17], alpha2_1);
                S2[18] = mul_f32x2(S2[18], alpha2_1);
                S2[19] = mul_f32x2(S2[19], alpha2_1);
                S2[20] = mul_f32x2(S2[20], alpha2_1);
                S2[21] = mul_f32x2(S2[21], alpha2_1);
                S2[22] = mul_f32x2(S2[22], alpha2_1);
                S2[23] = mul_f32x2(S2[23], alpha2_1);
                S2[24] = mul_f32x2(S2[24], alpha2_1);
                S2[25] = mul_f32x2(S2[25], alpha2_1);
                S2[26] = mul_f32x2(S2[26], alpha2_1);
                S2[27] = mul_f32x2(S2[27], alpha2_1);
                S2[28] = mul_f32x2(S2[28], alpha2_1);
                S2[29] = mul_f32x2(S2[29], alpha2_1);
                S2[30] = mul_f32x2(S2[30], alpha2_1);
                S2[31] = mul_f32x2(S2[31], alpha2_1);
                S2[32] = mul_f32x2(S2[32], alpha2_1);
                S2[33] = mul_f32x2(S2[33], alpha2_1);
                S2[34] = mul_f32x2(S2[34], alpha2_1);
                S2[35] = mul_f32x2(S2[35], alpha2_1);
                S2[36] = mul_f32x2(S2[36], alpha2_1);
                S2[37] = mul_f32x2(S2[37], alpha2_1);
                S2[38] = mul_f32x2(S2[38], alpha2_1);
                S2[39] = mul_f32x2(S2[39], alpha2_1);
                S2[40] = mul_f32x2(S2[40], alpha2_1);
                S2[41] = mul_f32x2(S2[41], alpha2_1);
                S2[42] = mul_f32x2(S2[42], alpha2_1);
                S2[43] = mul_f32x2(S2[43], alpha2_1);
                S2[44] = mul_f32x2(S2[44], alpha2_1);
                S2[45] = mul_f32x2(S2[45], alpha2_1);
                S2[46] = mul_f32x2(S2[46], alpha2_1);
                S2[47] = mul_f32x2(S2[47], alpha2_1);
                S2[48] = mul_f32x2(S2[48], alpha2_1);
                S2[49] = mul_f32x2(S2[49], alpha2_1);
                S2[50] = mul_f32x2(S2[50], alpha2_1);
                S2[51] = mul_f32x2(S2[51], alpha2_1);
                S2[52] = mul_f32x2(S2[52], alpha2_1);
                S2[53] = mul_f32x2(S2[53], alpha2_1);
                S2[54] = mul_f32x2(S2[54], alpha2_1);
                S2[55] = mul_f32x2(S2[55], alpha2_1);
                S2[56] = mul_f32x2(S2[56], alpha2_1);
                S2[57] = mul_f32x2(S2[57], alpha2_1);
                S2[58] = mul_f32x2(S2[58], alpha2_1);
                S2[59] = mul_f32x2(S2[59], alpha2_1);
                S2[60] = mul_f32x2(S2[60], alpha2_1);
                S2[61] = mul_f32x2(S2[61], alpha2_1);
                S2[62] = mul_f32x2(S2[62], alpha2_1);
                S2[63] = mul_f32x2(S2[63], alpha2_1);
#endif
                int m_1 = t_2;
                unsigned int kbase_1 = sK_addr + (unsigned int)(m_1 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(kbase_1));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(kbase_1 + 64));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(kbase_1 + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(kbase_1 + 192));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 3]))
                    : "r"(kbase_1 + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 3]))
                    : "r"(kbase_1 + 320));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 3]))
                    : "r"(kbase_1 + 384));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 3]))
                    : "r"(kbase_1 + 448));
#if __CUDA_ARCH__ == 900
#else
                k2[0] = make_float2(k_regs[0], k_regs[1]);
                k2[1] = make_float2(k_regs[2], k_regs[3]);
                k2[2] = make_float2(k_regs[4], k_regs[5]);
                k2[3] = make_float2(k_regs[6], k_regs[7]);
                k2[4] = make_float2(k_regs[8], k_regs[9]);
                k2[5] = make_float2(k_regs[10], k_regs[11]);
                k2[6] = make_float2(k_regs[12], k_regs[13]);
                k2[7] = make_float2(k_regs[14], k_regs[15]);
                k2[8] = make_float2(k_regs[16], k_regs[17]);
                k2[9] = make_float2(k_regs[18], k_regs[19]);
                k2[10] = make_float2(k_regs[20], k_regs[21]);
                k2[11] = make_float2(k_regs[22], k_regs[23]);
                k2[12] = make_float2(k_regs[24], k_regs[25]);
                k2[13] = make_float2(k_regs[26], k_regs[27]);
                k2[14] = make_float2(k_regs[28], k_regs[29]);
                k2[15] = make_float2(k_regs[30], k_regs[31]);
#endif
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 3]))
                    : "r"(sV_addr + (unsigned int)(m_1 * 256) + group_byte));
                float beta_1 = sBeta[m_1];
#if __CUDA_ARCH__ == 900
                float acc0_x_7 = 0.0f;
                float acc0_y_7 = 0.0f;
                float acc1_x_7 = 0.0f;
                float acc1_y_7 = 0.0f;
                float _fma_463;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_463) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x_7));
                acc0_x_7 = _fma_463;
                float _fma_464;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_464) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y_7));
                acc0_y_7 = _fma_464;
                float _fma_465;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_465) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x_7));
                acc1_x_7 = _fma_465;
                float _fma_466;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_466) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y_7));
                acc1_y_7 = _fma_466;
                float _fma_467;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_467) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x_7));
                acc0_x_7 = _fma_467;
                float _fma_468;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_468) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y_7));
                acc0_y_7 = _fma_468;
                float _fma_469;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_469) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x_7));
                acc1_x_7 = _fma_469;
                float _fma_470;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_470) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y_7));
                acc1_y_7 = _fma_470;
                float _fma_471;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_471) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x_7));
                acc0_x_7 = _fma_471;
                float _fma_472;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_472) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y_7));
                acc0_y_7 = _fma_472;
                float _fma_473;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_473) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x_7));
                acc1_x_7 = _fma_473;
                float _fma_474;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_474) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y_7));
                acc1_y_7 = _fma_474;
                float _fma_475;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_475) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x_7));
                acc0_x_7 = _fma_475;
                float _fma_476;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_476) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y_7));
                acc0_y_7 = _fma_476;
                float _fma_477;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_477) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x_7));
                acc1_x_7 = _fma_477;
                float _fma_478;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_478) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y_7));
                acc1_y_7 = _fma_478;
                float _fma_479;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_479) : "f"(S[16]), "f"(k_regs[16]), "f"(acc0_x_7));
                acc0_x_7 = _fma_479;
                float _fma_480;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_480) : "f"(S[17]), "f"(k_regs[17]), "f"(acc0_y_7));
                acc0_y_7 = _fma_480;
                float _fma_481;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_481) : "f"(S[18]), "f"(k_regs[18]), "f"(acc1_x_7));
                acc1_x_7 = _fma_481;
                float _fma_482;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_482) : "f"(S[19]), "f"(k_regs[19]), "f"(acc1_y_7));
                acc1_y_7 = _fma_482;
                float _fma_483;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_483) : "f"(S[20]), "f"(k_regs[20]), "f"(acc0_x_7));
                acc0_x_7 = _fma_483;
                float _fma_484;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_484) : "f"(S[21]), "f"(k_regs[21]), "f"(acc0_y_7));
                acc0_y_7 = _fma_484;
                float _fma_485;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_485) : "f"(S[22]), "f"(k_regs[22]), "f"(acc1_x_7));
                acc1_x_7 = _fma_485;
                float _fma_486;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_486) : "f"(S[23]), "f"(k_regs[23]), "f"(acc1_y_7));
                acc1_y_7 = _fma_486;
                float _fma_487;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_487) : "f"(S[24]), "f"(k_regs[24]), "f"(acc0_x_7));
                acc0_x_7 = _fma_487;
                float _fma_488;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_488) : "f"(S[25]), "f"(k_regs[25]), "f"(acc0_y_7));
                acc0_y_7 = _fma_488;
                float _fma_489;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_489) : "f"(S[26]), "f"(k_regs[26]), "f"(acc1_x_7));
                acc1_x_7 = _fma_489;
                float _fma_490;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_490) : "f"(S[27]), "f"(k_regs[27]), "f"(acc1_y_7));
                acc1_y_7 = _fma_490;
                float _fma_491;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_491) : "f"(S[28]), "f"(k_regs[28]), "f"(acc0_x_7));
                acc0_x_7 = _fma_491;
                float _fma_492;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_492) : "f"(S[29]), "f"(k_regs[29]), "f"(acc0_y_7));
                acc0_y_7 = _fma_492;
                float _fma_493;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_493) : "f"(S[30]), "f"(k_regs[30]), "f"(acc1_x_7));
                acc1_x_7 = _fma_493;
                float _fma_494;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_494) : "f"(S[31]), "f"(k_regs[31]), "f"(acc1_y_7));
                acc1_y_7 = _fma_494;
                float _add_495;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_495) : "f"(acc0_x_7), "f"(acc1_x_7));
                float _add_496;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_496) : "f"(acc0_y_7), "f"(acc1_y_7));
                float dot_7 = _add_495 + _add_496;
                float _shfl_xor_sync_497 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 1);
                dot_7 = dot_7 + _shfl_xor_sync_497;
                float _shfl_xor_sync_498 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 2);
                dot_7 = dot_7 + _shfl_xor_sync_498;
#else
                float2 acc0_7 = make_float2(0.0f, 0.0f);
                acc0_7 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[8], k2[8], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[9], k2[9], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[10], k2[10], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[11], k2[11], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[12], k2[12], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[13], k2[13], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[14], k2[14], acc0_7);
                acc0_7 = fma_f32x2_rn_ftz(S2[15], k2[15], acc0_7);
                float dot_7 = acc0_7.x + acc0_7.y;
                float _shfl_xor_sync_59 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 1);
                dot_7 = dot_7 + _shfl_xor_sync_59;
                float _shfl_xor_sync_60 = __shfl_xor_sync(0xFFFFFFFF, dot_7, 2);
                dot_7 = dot_7 + _shfl_xor_sync_60;
#endif
                float vn_4 = (v_regs[0] - dot_7) * beta_1;
#if __CUDA_ARCH__ == 900
                float _fma_499;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_499) : "f"(k_regs[0]), "f"(vn_4), "f"(S[0]));
                S[0] = _fma_499;
                float _fma_500;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_500) : "f"(k_regs[1]), "f"(vn_4), "f"(S[1]));
                S[1] = _fma_500;
                float _fma_501;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_501) : "f"(k_regs[2]), "f"(vn_4), "f"(S[2]));
                S[2] = _fma_501;
                float _fma_502;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_502) : "f"(k_regs[3]), "f"(vn_4), "f"(S[3]));
                S[3] = _fma_502;
                float _fma_503;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_503) : "f"(k_regs[4]), "f"(vn_4), "f"(S[4]));
                S[4] = _fma_503;
                float _fma_504;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_504) : "f"(k_regs[5]), "f"(vn_4), "f"(S[5]));
                S[5] = _fma_504;
                float _fma_505;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_505) : "f"(k_regs[6]), "f"(vn_4), "f"(S[6]));
                S[6] = _fma_505;
                float _fma_506;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_506) : "f"(k_regs[7]), "f"(vn_4), "f"(S[7]));
                S[7] = _fma_506;
                float _fma_507;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_507) : "f"(k_regs[8]), "f"(vn_4), "f"(S[8]));
                S[8] = _fma_507;
                float _fma_508;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_508) : "f"(k_regs[9]), "f"(vn_4), "f"(S[9]));
                S[9] = _fma_508;
                float _fma_509;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_509) : "f"(k_regs[10]), "f"(vn_4), "f"(S[10]));
                S[10] = _fma_509;
                float _fma_510;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_510) : "f"(k_regs[11]), "f"(vn_4), "f"(S[11]));
                S[11] = _fma_510;
                float _fma_511;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_511) : "f"(k_regs[12]), "f"(vn_4), "f"(S[12]));
                S[12] = _fma_511;
                float _fma_512;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_512) : "f"(k_regs[13]), "f"(vn_4), "f"(S[13]));
                S[13] = _fma_512;
                float _fma_513;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_513) : "f"(k_regs[14]), "f"(vn_4), "f"(S[14]));
                S[14] = _fma_513;
                float _fma_514;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_514) : "f"(k_regs[15]), "f"(vn_4), "f"(S[15]));
                S[15] = _fma_514;
                float _fma_515;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_515) : "f"(k_regs[16]), "f"(vn_4), "f"(S[16]));
                S[16] = _fma_515;
                float _fma_516;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_516) : "f"(k_regs[17]), "f"(vn_4), "f"(S[17]));
                S[17] = _fma_516;
                float _fma_517;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_517) : "f"(k_regs[18]), "f"(vn_4), "f"(S[18]));
                S[18] = _fma_517;
                float _fma_518;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_518) : "f"(k_regs[19]), "f"(vn_4), "f"(S[19]));
                S[19] = _fma_518;
                float _fma_519;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_519) : "f"(k_regs[20]), "f"(vn_4), "f"(S[20]));
                S[20] = _fma_519;
                float _fma_520;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_520) : "f"(k_regs[21]), "f"(vn_4), "f"(S[21]));
                S[21] = _fma_520;
                float _fma_521;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_521) : "f"(k_regs[22]), "f"(vn_4), "f"(S[22]));
                S[22] = _fma_521;
                float _fma_522;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_522) : "f"(k_regs[23]), "f"(vn_4), "f"(S[23]));
                S[23] = _fma_522;
                float _fma_523;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_523) : "f"(k_regs[24]), "f"(vn_4), "f"(S[24]));
                S[24] = _fma_523;
                float _fma_524;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_524) : "f"(k_regs[25]), "f"(vn_4), "f"(S[25]));
                S[25] = _fma_524;
                float _fma_525;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_525) : "f"(k_regs[26]), "f"(vn_4), "f"(S[26]));
                S[26] = _fma_525;
                float _fma_526;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_526) : "f"(k_regs[27]), "f"(vn_4), "f"(S[27]));
                S[27] = _fma_526;
                float _fma_527;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_527) : "f"(k_regs[28]), "f"(vn_4), "f"(S[28]));
                S[28] = _fma_527;
                float _fma_528;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_528) : "f"(k_regs[29]), "f"(vn_4), "f"(S[29]));
                S[29] = _fma_528;
                float _fma_529;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_529) : "f"(k_regs[30]), "f"(vn_4), "f"(S[30]));
                S[30] = _fma_529;
                float _fma_530;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_530) : "f"(k_regs[31]), "f"(vn_4), "f"(S[31]));
                S[31] = _fma_530;
                float acc0_x_7_1 = 0.0f;
                float acc0_y_7_1 = 0.0f;
                float acc1_x_7_1 = 0.0f;
                float acc1_y_7_1 = 0.0f;
                float _fma_531;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_531) : "f"(S[32]), "f"(k_regs[0]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_531;
                float _fma_532;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_532) : "f"(S[33]), "f"(k_regs[1]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_532;
                float _fma_533;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_533) : "f"(S[34]), "f"(k_regs[2]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_533;
                float _fma_534;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_534) : "f"(S[35]), "f"(k_regs[3]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_534;
                float _fma_535;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_535) : "f"(S[36]), "f"(k_regs[4]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_535;
                float _fma_536;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_536) : "f"(S[37]), "f"(k_regs[5]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_536;
                float _fma_537;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_537) : "f"(S[38]), "f"(k_regs[6]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_537;
                float _fma_538;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_538) : "f"(S[39]), "f"(k_regs[7]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_538;
                float _fma_539;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_539) : "f"(S[40]), "f"(k_regs[8]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_539;
                float _fma_540;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_540) : "f"(S[41]), "f"(k_regs[9]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_540;
                float _fma_541;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_541) : "f"(S[42]), "f"(k_regs[10]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_541;
                float _fma_542;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_542) : "f"(S[43]), "f"(k_regs[11]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_542;
                float _fma_543;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_543) : "f"(S[44]), "f"(k_regs[12]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_543;
                float _fma_544;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_544) : "f"(S[45]), "f"(k_regs[13]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_544;
                float _fma_545;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_545) : "f"(S[46]), "f"(k_regs[14]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_545;
                float _fma_546;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_546) : "f"(S[47]), "f"(k_regs[15]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_546;
                float _fma_547;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_547) : "f"(S[48]), "f"(k_regs[16]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_547;
                float _fma_548;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_548) : "f"(S[49]), "f"(k_regs[17]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_548;
                float _fma_549;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_549) : "f"(S[50]), "f"(k_regs[18]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_549;
                float _fma_550;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_550) : "f"(S[51]), "f"(k_regs[19]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_550;
                float _fma_551;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_551) : "f"(S[52]), "f"(k_regs[20]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_551;
                float _fma_552;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_552) : "f"(S[53]), "f"(k_regs[21]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_552;
                float _fma_553;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_553) : "f"(S[54]), "f"(k_regs[22]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_553;
                float _fma_554;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_554) : "f"(S[55]), "f"(k_regs[23]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_554;
                float _fma_555;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_555) : "f"(S[56]), "f"(k_regs[24]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_555;
                float _fma_556;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_556) : "f"(S[57]), "f"(k_regs[25]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_556;
                float _fma_557;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_557) : "f"(S[58]), "f"(k_regs[26]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_557;
                float _fma_558;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_558) : "f"(S[59]), "f"(k_regs[27]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_558;
                float _fma_559;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_559) : "f"(S[60]), "f"(k_regs[28]), "f"(acc0_x_7_1));
                acc0_x_7_1 = _fma_559;
                float _fma_560;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_560) : "f"(S[61]), "f"(k_regs[29]), "f"(acc0_y_7_1));
                acc0_y_7_1 = _fma_560;
                float _fma_561;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_561) : "f"(S[62]), "f"(k_regs[30]), "f"(acc1_x_7_1));
                acc1_x_7_1 = _fma_561;
                float _fma_562;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_562) : "f"(S[63]), "f"(k_regs[31]), "f"(acc1_y_7_1));
                acc1_y_7_1 = _fma_562;
                float _add_563;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_563) : "f"(acc0_x_7_1), "f"(acc1_x_7_1));
                float _add_564;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_564) : "f"(acc0_y_7_1), "f"(acc1_y_7_1));
                float dot_7_1 = _add_563 + _add_564;
                float _shfl_xor_sync_565 = __shfl_xor_sync(0xFFFFFFFF, dot_7_1, 1);
                dot_7_1 = dot_7_1 + _shfl_xor_sync_565;
                float _shfl_xor_sync_566 = __shfl_xor_sync(0xFFFFFFFF, dot_7_1, 2);
                dot_7_1 = dot_7_1 + _shfl_xor_sync_566;
#else
                float2 vn2_4 = make_float2(vn_4, vn_4);
                S2[0] = fma_f32x2_rn_ftz(k2[0], vn2_4, S2[0]);
                S2[1] = fma_f32x2_rn_ftz(k2[1], vn2_4, S2[1]);
                S2[2] = fma_f32x2_rn_ftz(k2[2], vn2_4, S2[2]);
                S2[3] = fma_f32x2_rn_ftz(k2[3], vn2_4, S2[3]);
                S2[4] = fma_f32x2_rn_ftz(k2[4], vn2_4, S2[4]);
                S2[5] = fma_f32x2_rn_ftz(k2[5], vn2_4, S2[5]);
                S2[6] = fma_f32x2_rn_ftz(k2[6], vn2_4, S2[6]);
                S2[7] = fma_f32x2_rn_ftz(k2[7], vn2_4, S2[7]);
                S2[8] = fma_f32x2_rn_ftz(k2[8], vn2_4, S2[8]);
                S2[9] = fma_f32x2_rn_ftz(k2[9], vn2_4, S2[9]);
                S2[10] = fma_f32x2_rn_ftz(k2[10], vn2_4, S2[10]);
                S2[11] = fma_f32x2_rn_ftz(k2[11], vn2_4, S2[11]);
                S2[12] = fma_f32x2_rn_ftz(k2[12], vn2_4, S2[12]);
                S2[13] = fma_f32x2_rn_ftz(k2[13], vn2_4, S2[13]);
                S2[14] = fma_f32x2_rn_ftz(k2[14], vn2_4, S2[14]);
                S2[15] = fma_f32x2_rn_ftz(k2[15], vn2_4, S2[15]);
                float2 acc0_7_1 = make_float2(0.0f, 0.0f);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[24], k2[8], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[25], k2[9], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[26], k2[10], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[27], k2[11], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[28], k2[12], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[29], k2[13], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[30], k2[14], acc0_7_1);
                acc0_7_1 = fma_f32x2_rn_ftz(S2[31], k2[15], acc0_7_1);
                float dot_7_1 = acc0_7_1.x + acc0_7_1.y;
                float _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, dot_7_1, 1);
                dot_7_1 = dot_7_1 + _shfl_xor_sync_61;
                float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, dot_7_1, 2);
                dot_7_1 = dot_7_1 + _shfl_xor_sync_62;
#endif
                float vn_5 = (v_regs[1] - dot_7_1) * beta_1;
#if __CUDA_ARCH__ == 900
                float _fma_567;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_567) : "f"(k_regs[0]), "f"(vn_5), "f"(S[32]));
                S[32] = _fma_567;
                float _fma_568;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_568) : "f"(k_regs[1]), "f"(vn_5), "f"(S[33]));
                S[33] = _fma_568;
                float _fma_569;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_569) : "f"(k_regs[2]), "f"(vn_5), "f"(S[34]));
                S[34] = _fma_569;
                float _fma_570;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_570) : "f"(k_regs[3]), "f"(vn_5), "f"(S[35]));
                S[35] = _fma_570;
                float _fma_571;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_571) : "f"(k_regs[4]), "f"(vn_5), "f"(S[36]));
                S[36] = _fma_571;
                float _fma_572;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_572) : "f"(k_regs[5]), "f"(vn_5), "f"(S[37]));
                S[37] = _fma_572;
                float _fma_573;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_573) : "f"(k_regs[6]), "f"(vn_5), "f"(S[38]));
                S[38] = _fma_573;
                float _fma_574;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_574) : "f"(k_regs[7]), "f"(vn_5), "f"(S[39]));
                S[39] = _fma_574;
                float _fma_575;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_575) : "f"(k_regs[8]), "f"(vn_5), "f"(S[40]));
                S[40] = _fma_575;
                float _fma_576;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_576) : "f"(k_regs[9]), "f"(vn_5), "f"(S[41]));
                S[41] = _fma_576;
                float _fma_577;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_577) : "f"(k_regs[10]), "f"(vn_5), "f"(S[42]));
                S[42] = _fma_577;
                float _fma_578;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_578) : "f"(k_regs[11]), "f"(vn_5), "f"(S[43]));
                S[43] = _fma_578;
                float _fma_579;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_579) : "f"(k_regs[12]), "f"(vn_5), "f"(S[44]));
                S[44] = _fma_579;
                float _fma_580;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_580) : "f"(k_regs[13]), "f"(vn_5), "f"(S[45]));
                S[45] = _fma_580;
                float _fma_581;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_581) : "f"(k_regs[14]), "f"(vn_5), "f"(S[46]));
                S[46] = _fma_581;
                float _fma_582;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_582) : "f"(k_regs[15]), "f"(vn_5), "f"(S[47]));
                S[47] = _fma_582;
                float _fma_583;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_583) : "f"(k_regs[16]), "f"(vn_5), "f"(S[48]));
                S[48] = _fma_583;
                float _fma_584;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_584) : "f"(k_regs[17]), "f"(vn_5), "f"(S[49]));
                S[49] = _fma_584;
                float _fma_585;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_585) : "f"(k_regs[18]), "f"(vn_5), "f"(S[50]));
                S[50] = _fma_585;
                float _fma_586;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_586) : "f"(k_regs[19]), "f"(vn_5), "f"(S[51]));
                S[51] = _fma_586;
                float _fma_587;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_587) : "f"(k_regs[20]), "f"(vn_5), "f"(S[52]));
                S[52] = _fma_587;
                float _fma_588;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_588) : "f"(k_regs[21]), "f"(vn_5), "f"(S[53]));
                S[53] = _fma_588;
                float _fma_589;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_589) : "f"(k_regs[22]), "f"(vn_5), "f"(S[54]));
                S[54] = _fma_589;
                float _fma_590;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_590) : "f"(k_regs[23]), "f"(vn_5), "f"(S[55]));
                S[55] = _fma_590;
                float _fma_591;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_591) : "f"(k_regs[24]), "f"(vn_5), "f"(S[56]));
                S[56] = _fma_591;
                float _fma_592;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_592) : "f"(k_regs[25]), "f"(vn_5), "f"(S[57]));
                S[57] = _fma_592;
                float _fma_593;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_593) : "f"(k_regs[26]), "f"(vn_5), "f"(S[58]));
                S[58] = _fma_593;
                float _fma_594;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_594) : "f"(k_regs[27]), "f"(vn_5), "f"(S[59]));
                S[59] = _fma_594;
                float _fma_595;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_595) : "f"(k_regs[28]), "f"(vn_5), "f"(S[60]));
                S[60] = _fma_595;
                float _fma_596;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_596) : "f"(k_regs[29]), "f"(vn_5), "f"(S[61]));
                S[61] = _fma_596;
                float _fma_597;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_597) : "f"(k_regs[30]), "f"(vn_5), "f"(S[62]));
                S[62] = _fma_597;
                float _fma_598;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_598) : "f"(k_regs[31]), "f"(vn_5), "f"(S[63]));
                S[63] = _fma_598;
                float acc0_x_8 = 0.0f;
                float acc0_y_8 = 0.0f;
                float acc1_x_8 = 0.0f;
                float acc1_y_8 = 0.0f;
                float _fma_599;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_599) : "f"(S[64]), "f"(k_regs[0]), "f"(acc0_x_8));
                acc0_x_8 = _fma_599;
                float _fma_600;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_600) : "f"(S[65]), "f"(k_regs[1]), "f"(acc0_y_8));
                acc0_y_8 = _fma_600;
                float _fma_601;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_601) : "f"(S[66]), "f"(k_regs[2]), "f"(acc1_x_8));
                acc1_x_8 = _fma_601;
                float _fma_602;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_602) : "f"(S[67]), "f"(k_regs[3]), "f"(acc1_y_8));
                acc1_y_8 = _fma_602;
                float _fma_603;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_603) : "f"(S[68]), "f"(k_regs[4]), "f"(acc0_x_8));
                acc0_x_8 = _fma_603;
                float _fma_604;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_604) : "f"(S[69]), "f"(k_regs[5]), "f"(acc0_y_8));
                acc0_y_8 = _fma_604;
                float _fma_605;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_605) : "f"(S[70]), "f"(k_regs[6]), "f"(acc1_x_8));
                acc1_x_8 = _fma_605;
                float _fma_606;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_606) : "f"(S[71]), "f"(k_regs[7]), "f"(acc1_y_8));
                acc1_y_8 = _fma_606;
                float _fma_607;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_607) : "f"(S[72]), "f"(k_regs[8]), "f"(acc0_x_8));
                acc0_x_8 = _fma_607;
                float _fma_608;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_608) : "f"(S[73]), "f"(k_regs[9]), "f"(acc0_y_8));
                acc0_y_8 = _fma_608;
                float _fma_609;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_609) : "f"(S[74]), "f"(k_regs[10]), "f"(acc1_x_8));
                acc1_x_8 = _fma_609;
                float _fma_610;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_610) : "f"(S[75]), "f"(k_regs[11]), "f"(acc1_y_8));
                acc1_y_8 = _fma_610;
                float _fma_611;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_611) : "f"(S[76]), "f"(k_regs[12]), "f"(acc0_x_8));
                acc0_x_8 = _fma_611;
                float _fma_612;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_612) : "f"(S[77]), "f"(k_regs[13]), "f"(acc0_y_8));
                acc0_y_8 = _fma_612;
                float _fma_613;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_613) : "f"(S[78]), "f"(k_regs[14]), "f"(acc1_x_8));
                acc1_x_8 = _fma_613;
                float _fma_614;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_614) : "f"(S[79]), "f"(k_regs[15]), "f"(acc1_y_8));
                acc1_y_8 = _fma_614;
                float _fma_615;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_615) : "f"(S[80]), "f"(k_regs[16]), "f"(acc0_x_8));
                acc0_x_8 = _fma_615;
                float _fma_616;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_616) : "f"(S[81]), "f"(k_regs[17]), "f"(acc0_y_8));
                acc0_y_8 = _fma_616;
                float _fma_617;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_617) : "f"(S[82]), "f"(k_regs[18]), "f"(acc1_x_8));
                acc1_x_8 = _fma_617;
                float _fma_618;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_618) : "f"(S[83]), "f"(k_regs[19]), "f"(acc1_y_8));
                acc1_y_8 = _fma_618;
                float _fma_619;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_619) : "f"(S[84]), "f"(k_regs[20]), "f"(acc0_x_8));
                acc0_x_8 = _fma_619;
                float _fma_620;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_620) : "f"(S[85]), "f"(k_regs[21]), "f"(acc0_y_8));
                acc0_y_8 = _fma_620;
                float _fma_621;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_621) : "f"(S[86]), "f"(k_regs[22]), "f"(acc1_x_8));
                acc1_x_8 = _fma_621;
                float _fma_622;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_622) : "f"(S[87]), "f"(k_regs[23]), "f"(acc1_y_8));
                acc1_y_8 = _fma_622;
                float _fma_623;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_623) : "f"(S[88]), "f"(k_regs[24]), "f"(acc0_x_8));
                acc0_x_8 = _fma_623;
                float _fma_624;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_624) : "f"(S[89]), "f"(k_regs[25]), "f"(acc0_y_8));
                acc0_y_8 = _fma_624;
                float _fma_625;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_625) : "f"(S[90]), "f"(k_regs[26]), "f"(acc1_x_8));
                acc1_x_8 = _fma_625;
                float _fma_626;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_626) : "f"(S[91]), "f"(k_regs[27]), "f"(acc1_y_8));
                acc1_y_8 = _fma_626;
                float _fma_627;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_627) : "f"(S[92]), "f"(k_regs[28]), "f"(acc0_x_8));
                acc0_x_8 = _fma_627;
                float _fma_628;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_628) : "f"(S[93]), "f"(k_regs[29]), "f"(acc0_y_8));
                acc0_y_8 = _fma_628;
                float _fma_629;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_629) : "f"(S[94]), "f"(k_regs[30]), "f"(acc1_x_8));
                acc1_x_8 = _fma_629;
                float _fma_630;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_630) : "f"(S[95]), "f"(k_regs[31]), "f"(acc1_y_8));
                acc1_y_8 = _fma_630;
                float _add_631;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_631) : "f"(acc0_x_8), "f"(acc1_x_8));
                float _add_632;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_632) : "f"(acc0_y_8), "f"(acc1_y_8));
                float dot_8 = _add_631 + _add_632;
                float _shfl_xor_sync_633 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 1);
                dot_8 = dot_8 + _shfl_xor_sync_633;
                float _shfl_xor_sync_634 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 2);
                dot_8 = dot_8 + _shfl_xor_sync_634;
#else
                float2 vn2_5 = make_float2(vn_5, vn_5);
                S2[16] = fma_f32x2_rn_ftz(k2[0], vn2_5, S2[16]);
                S2[17] = fma_f32x2_rn_ftz(k2[1], vn2_5, S2[17]);
                S2[18] = fma_f32x2_rn_ftz(k2[2], vn2_5, S2[18]);
                S2[19] = fma_f32x2_rn_ftz(k2[3], vn2_5, S2[19]);
                S2[20] = fma_f32x2_rn_ftz(k2[4], vn2_5, S2[20]);
                S2[21] = fma_f32x2_rn_ftz(k2[5], vn2_5, S2[21]);
                S2[22] = fma_f32x2_rn_ftz(k2[6], vn2_5, S2[22]);
                S2[23] = fma_f32x2_rn_ftz(k2[7], vn2_5, S2[23]);
                S2[24] = fma_f32x2_rn_ftz(k2[8], vn2_5, S2[24]);
                S2[25] = fma_f32x2_rn_ftz(k2[9], vn2_5, S2[25]);
                S2[26] = fma_f32x2_rn_ftz(k2[10], vn2_5, S2[26]);
                S2[27] = fma_f32x2_rn_ftz(k2[11], vn2_5, S2[27]);
                S2[28] = fma_f32x2_rn_ftz(k2[12], vn2_5, S2[28]);
                S2[29] = fma_f32x2_rn_ftz(k2[13], vn2_5, S2[29]);
                S2[30] = fma_f32x2_rn_ftz(k2[14], vn2_5, S2[30]);
                S2[31] = fma_f32x2_rn_ftz(k2[15], vn2_5, S2[31]);
                float2 acc0_8 = make_float2(0.0f, 0.0f);
                acc0_8 = fma_f32x2_rn_ftz(S2[32], k2[0], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[33], k2[1], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[34], k2[2], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[35], k2[3], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[36], k2[4], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[37], k2[5], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[38], k2[6], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[39], k2[7], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[40], k2[8], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[41], k2[9], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[42], k2[10], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[43], k2[11], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[44], k2[12], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[45], k2[13], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[46], k2[14], acc0_8);
                acc0_8 = fma_f32x2_rn_ftz(S2[47], k2[15], acc0_8);
                float dot_8 = acc0_8.x + acc0_8.y;
                float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 1);
                dot_8 = dot_8 + _shfl_xor_sync_63;
                float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, dot_8, 2);
                dot_8 = dot_8 + _shfl_xor_sync_64;
#endif
                float vn_6 = (v_regs[2] - dot_8) * beta_1;
#if __CUDA_ARCH__ == 900
                float _fma_635;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_635) : "f"(k_regs[0]), "f"(vn_6), "f"(S[64]));
                S[64] = _fma_635;
                float _fma_636;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_636) : "f"(k_regs[1]), "f"(vn_6), "f"(S[65]));
                S[65] = _fma_636;
                float _fma_637;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_637) : "f"(k_regs[2]), "f"(vn_6), "f"(S[66]));
                S[66] = _fma_637;
                float _fma_638;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_638) : "f"(k_regs[3]), "f"(vn_6), "f"(S[67]));
                S[67] = _fma_638;
                float _fma_639;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_639) : "f"(k_regs[4]), "f"(vn_6), "f"(S[68]));
                S[68] = _fma_639;
                float _fma_640;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_640) : "f"(k_regs[5]), "f"(vn_6), "f"(S[69]));
                S[69] = _fma_640;
                float _fma_641;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_641) : "f"(k_regs[6]), "f"(vn_6), "f"(S[70]));
                S[70] = _fma_641;
                float _fma_642;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_642) : "f"(k_regs[7]), "f"(vn_6), "f"(S[71]));
                S[71] = _fma_642;
                float _fma_643;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_643) : "f"(k_regs[8]), "f"(vn_6), "f"(S[72]));
                S[72] = _fma_643;
                float _fma_644;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_644) : "f"(k_regs[9]), "f"(vn_6), "f"(S[73]));
                S[73] = _fma_644;
                float _fma_645;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_645) : "f"(k_regs[10]), "f"(vn_6), "f"(S[74]));
                S[74] = _fma_645;
                float _fma_646;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_646) : "f"(k_regs[11]), "f"(vn_6), "f"(S[75]));
                S[75] = _fma_646;
                float _fma_647;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_647) : "f"(k_regs[12]), "f"(vn_6), "f"(S[76]));
                S[76] = _fma_647;
                float _fma_648;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_648) : "f"(k_regs[13]), "f"(vn_6), "f"(S[77]));
                S[77] = _fma_648;
                float _fma_649;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_649) : "f"(k_regs[14]), "f"(vn_6), "f"(S[78]));
                S[78] = _fma_649;
                float _fma_650;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_650) : "f"(k_regs[15]), "f"(vn_6), "f"(S[79]));
                S[79] = _fma_650;
                float _fma_651;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_651) : "f"(k_regs[16]), "f"(vn_6), "f"(S[80]));
                S[80] = _fma_651;
                float _fma_652;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_652) : "f"(k_regs[17]), "f"(vn_6), "f"(S[81]));
                S[81] = _fma_652;
                float _fma_653;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_653) : "f"(k_regs[18]), "f"(vn_6), "f"(S[82]));
                S[82] = _fma_653;
                float _fma_654;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_654) : "f"(k_regs[19]), "f"(vn_6), "f"(S[83]));
                S[83] = _fma_654;
                float _fma_655;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_655) : "f"(k_regs[20]), "f"(vn_6), "f"(S[84]));
                S[84] = _fma_655;
                float _fma_656;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_656) : "f"(k_regs[21]), "f"(vn_6), "f"(S[85]));
                S[85] = _fma_656;
                float _fma_657;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_657) : "f"(k_regs[22]), "f"(vn_6), "f"(S[86]));
                S[86] = _fma_657;
                float _fma_658;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_658) : "f"(k_regs[23]), "f"(vn_6), "f"(S[87]));
                S[87] = _fma_658;
                float _fma_659;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_659) : "f"(k_regs[24]), "f"(vn_6), "f"(S[88]));
                S[88] = _fma_659;
                float _fma_660;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_660) : "f"(k_regs[25]), "f"(vn_6), "f"(S[89]));
                S[89] = _fma_660;
                float _fma_661;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_661) : "f"(k_regs[26]), "f"(vn_6), "f"(S[90]));
                S[90] = _fma_661;
                float _fma_662;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_662) : "f"(k_regs[27]), "f"(vn_6), "f"(S[91]));
                S[91] = _fma_662;
                float _fma_663;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_663) : "f"(k_regs[28]), "f"(vn_6), "f"(S[92]));
                S[92] = _fma_663;
                float _fma_664;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_664) : "f"(k_regs[29]), "f"(vn_6), "f"(S[93]));
                S[93] = _fma_664;
                float _fma_665;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_665) : "f"(k_regs[30]), "f"(vn_6), "f"(S[94]));
                S[94] = _fma_665;
                float _fma_666;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_666) : "f"(k_regs[31]), "f"(vn_6), "f"(S[95]));
                S[95] = _fma_666;
                float acc0_x_9 = 0.0f;
                float acc0_y_9 = 0.0f;
                float acc1_x_9 = 0.0f;
                float acc1_y_9 = 0.0f;
                float _fma_667;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_667) : "f"(S[96]), "f"(k_regs[0]), "f"(acc0_x_9));
                acc0_x_9 = _fma_667;
                float _fma_668;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_668) : "f"(S[97]), "f"(k_regs[1]), "f"(acc0_y_9));
                acc0_y_9 = _fma_668;
                float _fma_669;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_669) : "f"(S[98]), "f"(k_regs[2]), "f"(acc1_x_9));
                acc1_x_9 = _fma_669;
                float _fma_670;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_670) : "f"(S[99]), "f"(k_regs[3]), "f"(acc1_y_9));
                acc1_y_9 = _fma_670;
                float _fma_671;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_671) : "f"(S[100]), "f"(k_regs[4]), "f"(acc0_x_9));
                acc0_x_9 = _fma_671;
                float _fma_672;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_672) : "f"(S[101]), "f"(k_regs[5]), "f"(acc0_y_9));
                acc0_y_9 = _fma_672;
                float _fma_673;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_673) : "f"(S[102]), "f"(k_regs[6]), "f"(acc1_x_9));
                acc1_x_9 = _fma_673;
                float _fma_674;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_674) : "f"(S[103]), "f"(k_regs[7]), "f"(acc1_y_9));
                acc1_y_9 = _fma_674;
                float _fma_675;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_675) : "f"(S[104]), "f"(k_regs[8]), "f"(acc0_x_9));
                acc0_x_9 = _fma_675;
                float _fma_676;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_676) : "f"(S[105]), "f"(k_regs[9]), "f"(acc0_y_9));
                acc0_y_9 = _fma_676;
                float _fma_677;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_677) : "f"(S[106]), "f"(k_regs[10]), "f"(acc1_x_9));
                acc1_x_9 = _fma_677;
                float _fma_678;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_678) : "f"(S[107]), "f"(k_regs[11]), "f"(acc1_y_9));
                acc1_y_9 = _fma_678;
                float _fma_679;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_679) : "f"(S[108]), "f"(k_regs[12]), "f"(acc0_x_9));
                acc0_x_9 = _fma_679;
                float _fma_680;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_680) : "f"(S[109]), "f"(k_regs[13]), "f"(acc0_y_9));
                acc0_y_9 = _fma_680;
                float _fma_681;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_681) : "f"(S[110]), "f"(k_regs[14]), "f"(acc1_x_9));
                acc1_x_9 = _fma_681;
                float _fma_682;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_682) : "f"(S[111]), "f"(k_regs[15]), "f"(acc1_y_9));
                acc1_y_9 = _fma_682;
                float _fma_683;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_683) : "f"(S[112]), "f"(k_regs[16]), "f"(acc0_x_9));
                acc0_x_9 = _fma_683;
                float _fma_684;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_684) : "f"(S[113]), "f"(k_regs[17]), "f"(acc0_y_9));
                acc0_y_9 = _fma_684;
                float _fma_685;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_685) : "f"(S[114]), "f"(k_regs[18]), "f"(acc1_x_9));
                acc1_x_9 = _fma_685;
                float _fma_686;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_686) : "f"(S[115]), "f"(k_regs[19]), "f"(acc1_y_9));
                acc1_y_9 = _fma_686;
                float _fma_687;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_687) : "f"(S[116]), "f"(k_regs[20]), "f"(acc0_x_9));
                acc0_x_9 = _fma_687;
                float _fma_688;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_688) : "f"(S[117]), "f"(k_regs[21]), "f"(acc0_y_9));
                acc0_y_9 = _fma_688;
                float _fma_689;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_689) : "f"(S[118]), "f"(k_regs[22]), "f"(acc1_x_9));
                acc1_x_9 = _fma_689;
                float _fma_690;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_690) : "f"(S[119]), "f"(k_regs[23]), "f"(acc1_y_9));
                acc1_y_9 = _fma_690;
                float _fma_691;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_691) : "f"(S[120]), "f"(k_regs[24]), "f"(acc0_x_9));
                acc0_x_9 = _fma_691;
                float _fma_692;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_692) : "f"(S[121]), "f"(k_regs[25]), "f"(acc0_y_9));
                acc0_y_9 = _fma_692;
                float _fma_693;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_693) : "f"(S[122]), "f"(k_regs[26]), "f"(acc1_x_9));
                acc1_x_9 = _fma_693;
                float _fma_694;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_694) : "f"(S[123]), "f"(k_regs[27]), "f"(acc1_y_9));
                acc1_y_9 = _fma_694;
                float _fma_695;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_695) : "f"(S[124]), "f"(k_regs[28]), "f"(acc0_x_9));
                acc0_x_9 = _fma_695;
                float _fma_696;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_696) : "f"(S[125]), "f"(k_regs[29]), "f"(acc0_y_9));
                acc0_y_9 = _fma_696;
                float _fma_697;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_697) : "f"(S[126]), "f"(k_regs[30]), "f"(acc1_x_9));
                acc1_x_9 = _fma_697;
                float _fma_698;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_698) : "f"(S[127]), "f"(k_regs[31]), "f"(acc1_y_9));
                acc1_y_9 = _fma_698;
                float _add_699;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_699) : "f"(acc0_x_9), "f"(acc1_x_9));
                float _add_700;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_700) : "f"(acc0_y_9), "f"(acc1_y_9));
                float dot_9 = _add_699 + _add_700;
                float _shfl_xor_sync_701 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 1);
                dot_9 = dot_9 + _shfl_xor_sync_701;
                float _shfl_xor_sync_702 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 2);
                dot_9 = dot_9 + _shfl_xor_sync_702;
#else
                float2 vn2_6 = make_float2(vn_6, vn_6);
                S2[32] = fma_f32x2_rn_ftz(k2[0], vn2_6, S2[32]);
                S2[33] = fma_f32x2_rn_ftz(k2[1], vn2_6, S2[33]);
                S2[34] = fma_f32x2_rn_ftz(k2[2], vn2_6, S2[34]);
                S2[35] = fma_f32x2_rn_ftz(k2[3], vn2_6, S2[35]);
                S2[36] = fma_f32x2_rn_ftz(k2[4], vn2_6, S2[36]);
                S2[37] = fma_f32x2_rn_ftz(k2[5], vn2_6, S2[37]);
                S2[38] = fma_f32x2_rn_ftz(k2[6], vn2_6, S2[38]);
                S2[39] = fma_f32x2_rn_ftz(k2[7], vn2_6, S2[39]);
                S2[40] = fma_f32x2_rn_ftz(k2[8], vn2_6, S2[40]);
                S2[41] = fma_f32x2_rn_ftz(k2[9], vn2_6, S2[41]);
                S2[42] = fma_f32x2_rn_ftz(k2[10], vn2_6, S2[42]);
                S2[43] = fma_f32x2_rn_ftz(k2[11], vn2_6, S2[43]);
                S2[44] = fma_f32x2_rn_ftz(k2[12], vn2_6, S2[44]);
                S2[45] = fma_f32x2_rn_ftz(k2[13], vn2_6, S2[45]);
                S2[46] = fma_f32x2_rn_ftz(k2[14], vn2_6, S2[46]);
                S2[47] = fma_f32x2_rn_ftz(k2[15], vn2_6, S2[47]);
                float2 acc0_9 = make_float2(0.0f, 0.0f);
                acc0_9 = fma_f32x2_rn_ftz(S2[48], k2[0], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[49], k2[1], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[50], k2[2], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[51], k2[3], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[52], k2[4], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[53], k2[5], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[54], k2[6], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[55], k2[7], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[56], k2[8], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[57], k2[9], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[58], k2[10], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[59], k2[11], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[60], k2[12], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[61], k2[13], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[62], k2[14], acc0_9);
                acc0_9 = fma_f32x2_rn_ftz(S2[63], k2[15], acc0_9);
                float dot_9 = acc0_9.x + acc0_9.y;
                float _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 1);
                dot_9 = dot_9 + _shfl_xor_sync_65;
                float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, dot_9, 2);
                dot_9 = dot_9 + _shfl_xor_sync_66;
#endif
                float vn_7 = (v_regs[3] - dot_9) * beta_1;
#if __CUDA_ARCH__ == 900
                float _fma_703;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_703) : "f"(k_regs[0]), "f"(vn_7), "f"(S[96]));
                S[96] = _fma_703;
                float _fma_704;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_704) : "f"(k_regs[1]), "f"(vn_7), "f"(S[97]));
                S[97] = _fma_704;
                float _fma_705;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_705) : "f"(k_regs[2]), "f"(vn_7), "f"(S[98]));
                S[98] = _fma_705;
                float _fma_706;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_706) : "f"(k_regs[3]), "f"(vn_7), "f"(S[99]));
                S[99] = _fma_706;
                float _fma_707;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_707) : "f"(k_regs[4]), "f"(vn_7), "f"(S[100]));
                S[100] = _fma_707;
                float _fma_708;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_708) : "f"(k_regs[5]), "f"(vn_7), "f"(S[101]));
                S[101] = _fma_708;
                float _fma_709;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_709) : "f"(k_regs[6]), "f"(vn_7), "f"(S[102]));
                S[102] = _fma_709;
                float _fma_710;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_710) : "f"(k_regs[7]), "f"(vn_7), "f"(S[103]));
                S[103] = _fma_710;
                float _fma_711;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_711) : "f"(k_regs[8]), "f"(vn_7), "f"(S[104]));
                S[104] = _fma_711;
                float _fma_712;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_712) : "f"(k_regs[9]), "f"(vn_7), "f"(S[105]));
                S[105] = _fma_712;
                float _fma_713;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_713) : "f"(k_regs[10]), "f"(vn_7), "f"(S[106]));
                S[106] = _fma_713;
                float _fma_714;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_714) : "f"(k_regs[11]), "f"(vn_7), "f"(S[107]));
                S[107] = _fma_714;
                float _fma_715;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_715) : "f"(k_regs[12]), "f"(vn_7), "f"(S[108]));
                S[108] = _fma_715;
                float _fma_716;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_716) : "f"(k_regs[13]), "f"(vn_7), "f"(S[109]));
                S[109] = _fma_716;
                float _fma_717;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_717) : "f"(k_regs[14]), "f"(vn_7), "f"(S[110]));
                S[110] = _fma_717;
                float _fma_718;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_718) : "f"(k_regs[15]), "f"(vn_7), "f"(S[111]));
                S[111] = _fma_718;
                float _fma_719;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_719) : "f"(k_regs[16]), "f"(vn_7), "f"(S[112]));
                S[112] = _fma_719;
                float _fma_720;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_720) : "f"(k_regs[17]), "f"(vn_7), "f"(S[113]));
                S[113] = _fma_720;
                float _fma_721;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_721) : "f"(k_regs[18]), "f"(vn_7), "f"(S[114]));
                S[114] = _fma_721;
                float _fma_722;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_722) : "f"(k_regs[19]), "f"(vn_7), "f"(S[115]));
                S[115] = _fma_722;
                float _fma_723;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_723) : "f"(k_regs[20]), "f"(vn_7), "f"(S[116]));
                S[116] = _fma_723;
                float _fma_724;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_724) : "f"(k_regs[21]), "f"(vn_7), "f"(S[117]));
                S[117] = _fma_724;
                float _fma_725;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_725) : "f"(k_regs[22]), "f"(vn_7), "f"(S[118]));
                S[118] = _fma_725;
                float _fma_726;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_726) : "f"(k_regs[23]), "f"(vn_7), "f"(S[119]));
                S[119] = _fma_726;
                float _fma_727;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_727) : "f"(k_regs[24]), "f"(vn_7), "f"(S[120]));
                S[120] = _fma_727;
                float _fma_728;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_728) : "f"(k_regs[25]), "f"(vn_7), "f"(S[121]));
                S[121] = _fma_728;
                float _fma_729;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_729) : "f"(k_regs[26]), "f"(vn_7), "f"(S[122]));
                S[122] = _fma_729;
                float _fma_730;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_730) : "f"(k_regs[27]), "f"(vn_7), "f"(S[123]));
                S[123] = _fma_730;
                float _fma_731;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_731) : "f"(k_regs[28]), "f"(vn_7), "f"(S[124]));
                S[124] = _fma_731;
                float _fma_732;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_732) : "f"(k_regs[29]), "f"(vn_7), "f"(S[125]));
                S[125] = _fma_732;
                float _fma_733;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_733) : "f"(k_regs[30]), "f"(vn_7), "f"(S[126]));
                S[126] = _fma_733;
                float _fma_734;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_734) : "f"(k_regs[31]), "f"(vn_7), "f"(S[127]));
                S[127] = _fma_734;
#else
                float2 vn2_7 = make_float2(vn_7, vn_7);
                S2[48] = fma_f32x2_rn_ftz(k2[0], vn2_7, S2[48]);
                S2[49] = fma_f32x2_rn_ftz(k2[1], vn2_7, S2[49]);
                S2[50] = fma_f32x2_rn_ftz(k2[2], vn2_7, S2[50]);
                S2[51] = fma_f32x2_rn_ftz(k2[3], vn2_7, S2[51]);
                S2[52] = fma_f32x2_rn_ftz(k2[4], vn2_7, S2[52]);
                S2[53] = fma_f32x2_rn_ftz(k2[5], vn2_7, S2[53]);
                S2[54] = fma_f32x2_rn_ftz(k2[6], vn2_7, S2[54]);
                S2[55] = fma_f32x2_rn_ftz(k2[7], vn2_7, S2[55]);
                S2[56] = fma_f32x2_rn_ftz(k2[8], vn2_7, S2[56]);
                S2[57] = fma_f32x2_rn_ftz(k2[9], vn2_7, S2[57]);
                S2[58] = fma_f32x2_rn_ftz(k2[10], vn2_7, S2[58]);
                S2[59] = fma_f32x2_rn_ftz(k2[11], vn2_7, S2[59]);
                S2[60] = fma_f32x2_rn_ftz(k2[12], vn2_7, S2[60]);
                S2[61] = fma_f32x2_rn_ftz(k2[13], vn2_7, S2[61]);
                S2[62] = fma_f32x2_rn_ftz(k2[14], vn2_7, S2[62]);
                S2[63] = fma_f32x2_rn_ftz(k2[15], vn2_7, S2[63]);
#endif
                unsigned int qbase_1 = sQ_addr + (unsigned int)(t_2 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(qbase_1));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(qbase_1 + 64));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(qbase_1 + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(qbase_1 + 192));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(16) + 3]))
                    : "r"(qbase_1 + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(20) + 3]))
                    : "r"(qbase_1 + 320));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(24) + 3]))
                    : "r"(qbase_1 + 384));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(28) + 3]))
                    : "r"(qbase_1 + 448));
#if __CUDA_ARCH__ == 900
                float acc0_x_10 = 0.0f;
                float acc0_y_10 = 0.0f;
                float acc1_x_10 = 0.0f;
                float acc1_y_10 = 0.0f;
                float _fma_735;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_735) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x_10));
                acc0_x_10 = _fma_735;
                float _fma_736;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_736) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y_10));
                acc0_y_10 = _fma_736;
                float _fma_737;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_737) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x_10));
                acc1_x_10 = _fma_737;
                float _fma_738;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_738) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y_10));
                acc1_y_10 = _fma_738;
                float _fma_739;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_739) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x_10));
                acc0_x_10 = _fma_739;
                float _fma_740;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_740) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y_10));
                acc0_y_10 = _fma_740;
                float _fma_741;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_741) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x_10));
                acc1_x_10 = _fma_741;
                float _fma_742;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_742) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y_10));
                acc1_y_10 = _fma_742;
                float _fma_743;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_743) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x_10));
                acc0_x_10 = _fma_743;
                float _fma_744;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_744) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y_10));
                acc0_y_10 = _fma_744;
                float _fma_745;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_745) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x_10));
                acc1_x_10 = _fma_745;
                float _fma_746;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_746) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y_10));
                acc1_y_10 = _fma_746;
                float _fma_747;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_747) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x_10));
                acc0_x_10 = _fma_747;
                float _fma_748;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_748) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y_10));
                acc0_y_10 = _fma_748;
                float _fma_749;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_749) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x_10));
                acc1_x_10 = _fma_749;
                float _fma_750;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_750) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y_10));
                acc1_y_10 = _fma_750;
                float _fma_751;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_751) : "f"(S[16]), "f"(k_regs[16]), "f"(acc0_x_10));
                acc0_x_10 = _fma_751;
                float _fma_752;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_752) : "f"(S[17]), "f"(k_regs[17]), "f"(acc0_y_10));
                acc0_y_10 = _fma_752;
                float _fma_753;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_753) : "f"(S[18]), "f"(k_regs[18]), "f"(acc1_x_10));
                acc1_x_10 = _fma_753;
                float _fma_754;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_754) : "f"(S[19]), "f"(k_regs[19]), "f"(acc1_y_10));
                acc1_y_10 = _fma_754;
                float _fma_755;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_755) : "f"(S[20]), "f"(k_regs[20]), "f"(acc0_x_10));
                acc0_x_10 = _fma_755;
                float _fma_756;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_756) : "f"(S[21]), "f"(k_regs[21]), "f"(acc0_y_10));
                acc0_y_10 = _fma_756;
                float _fma_757;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_757) : "f"(S[22]), "f"(k_regs[22]), "f"(acc1_x_10));
                acc1_x_10 = _fma_757;
                float _fma_758;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_758) : "f"(S[23]), "f"(k_regs[23]), "f"(acc1_y_10));
                acc1_y_10 = _fma_758;
                float _fma_759;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_759) : "f"(S[24]), "f"(k_regs[24]), "f"(acc0_x_10));
                acc0_x_10 = _fma_759;
                float _fma_760;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_760) : "f"(S[25]), "f"(k_regs[25]), "f"(acc0_y_10));
                acc0_y_10 = _fma_760;
                float _fma_761;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_761) : "f"(S[26]), "f"(k_regs[26]), "f"(acc1_x_10));
                acc1_x_10 = _fma_761;
                float _fma_762;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_762) : "f"(S[27]), "f"(k_regs[27]), "f"(acc1_y_10));
                acc1_y_10 = _fma_762;
                float _fma_763;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_763) : "f"(S[28]), "f"(k_regs[28]), "f"(acc0_x_10));
                acc0_x_10 = _fma_763;
                float _fma_764;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_764) : "f"(S[29]), "f"(k_regs[29]), "f"(acc0_y_10));
                acc0_y_10 = _fma_764;
                float _fma_765;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_765) : "f"(S[30]), "f"(k_regs[30]), "f"(acc1_x_10));
                acc1_x_10 = _fma_765;
                float _fma_766;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_766) : "f"(S[31]), "f"(k_regs[31]), "f"(acc1_y_10));
                acc1_y_10 = _fma_766;
                float _add_767;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_767) : "f"(acc0_x_10), "f"(acc1_x_10));
                float _add_768;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_768) : "f"(acc0_y_10), "f"(acc1_y_10));
                float dot_10 = _add_767 + _add_768;
                float _shfl_xor_sync_769 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 1);
                dot_10 = dot_10 + _shfl_xor_sync_769;
                float _shfl_xor_sync_770 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 2);
                dot_10 = dot_10 + _shfl_xor_sync_770;
#else
                k2[0] = make_float2(k_regs[0], k_regs[1]);
                k2[1] = make_float2(k_regs[2], k_regs[3]);
                k2[2] = make_float2(k_regs[4], k_regs[5]);
                k2[3] = make_float2(k_regs[6], k_regs[7]);
                k2[4] = make_float2(k_regs[8], k_regs[9]);
                k2[5] = make_float2(k_regs[10], k_regs[11]);
                k2[6] = make_float2(k_regs[12], k_regs[13]);
                k2[7] = make_float2(k_regs[14], k_regs[15]);
                k2[8] = make_float2(k_regs[16], k_regs[17]);
                k2[9] = make_float2(k_regs[18], k_regs[19]);
                k2[10] = make_float2(k_regs[20], k_regs[21]);
                k2[11] = make_float2(k_regs[22], k_regs[23]);
                k2[12] = make_float2(k_regs[24], k_regs[25]);
                k2[13] = make_float2(k_regs[26], k_regs[27]);
                k2[14] = make_float2(k_regs[28], k_regs[29]);
                k2[15] = make_float2(k_regs[30], k_regs[31]);
                float2 acc0_10 = make_float2(0.0f, 0.0f);
                acc0_10 = fma_f32x2_rn_ftz(S2[0], k2[0], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[1], k2[1], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[2], k2[2], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[3], k2[3], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[4], k2[4], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[5], k2[5], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[6], k2[6], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[7], k2[7], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[8], k2[8], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[9], k2[9], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[10], k2[10], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[11], k2[11], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[12], k2[12], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[13], k2[13], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[14], k2[14], acc0_10);
                acc0_10 = fma_f32x2_rn_ftz(S2[15], k2[15], acc0_10);
                float dot_10 = acc0_10.x + acc0_10.y;
                float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 1);
                dot_10 = dot_10 + _shfl_xor_sync_67;
                float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, dot_10, 2);
                dot_10 = dot_10 + _shfl_xor_sync_68;
#endif
                o4[0] = dot_10;
#if __CUDA_ARCH__ == 900
                float acc0_x_11 = 0.0f;
                float acc0_y_11 = 0.0f;
                float acc1_x_11 = 0.0f;
                float acc1_y_11 = 0.0f;
                float _fma_771;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_771) : "f"(S[32]), "f"(k_regs[0]), "f"(acc0_x_11));
                acc0_x_11 = _fma_771;
                float _fma_772;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_772) : "f"(S[33]), "f"(k_regs[1]), "f"(acc0_y_11));
                acc0_y_11 = _fma_772;
                float _fma_773;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_773) : "f"(S[34]), "f"(k_regs[2]), "f"(acc1_x_11));
                acc1_x_11 = _fma_773;
                float _fma_774;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_774) : "f"(S[35]), "f"(k_regs[3]), "f"(acc1_y_11));
                acc1_y_11 = _fma_774;
                float _fma_775;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_775) : "f"(S[36]), "f"(k_regs[4]), "f"(acc0_x_11));
                acc0_x_11 = _fma_775;
                float _fma_776;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_776) : "f"(S[37]), "f"(k_regs[5]), "f"(acc0_y_11));
                acc0_y_11 = _fma_776;
                float _fma_777;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_777) : "f"(S[38]), "f"(k_regs[6]), "f"(acc1_x_11));
                acc1_x_11 = _fma_777;
                float _fma_778;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_778) : "f"(S[39]), "f"(k_regs[7]), "f"(acc1_y_11));
                acc1_y_11 = _fma_778;
                float _fma_779;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_779) : "f"(S[40]), "f"(k_regs[8]), "f"(acc0_x_11));
                acc0_x_11 = _fma_779;
                float _fma_780;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_780) : "f"(S[41]), "f"(k_regs[9]), "f"(acc0_y_11));
                acc0_y_11 = _fma_780;
                float _fma_781;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_781) : "f"(S[42]), "f"(k_regs[10]), "f"(acc1_x_11));
                acc1_x_11 = _fma_781;
                float _fma_782;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_782) : "f"(S[43]), "f"(k_regs[11]), "f"(acc1_y_11));
                acc1_y_11 = _fma_782;
                float _fma_783;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_783) : "f"(S[44]), "f"(k_regs[12]), "f"(acc0_x_11));
                acc0_x_11 = _fma_783;
                float _fma_784;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_784) : "f"(S[45]), "f"(k_regs[13]), "f"(acc0_y_11));
                acc0_y_11 = _fma_784;
                float _fma_785;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_785) : "f"(S[46]), "f"(k_regs[14]), "f"(acc1_x_11));
                acc1_x_11 = _fma_785;
                float _fma_786;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_786) : "f"(S[47]), "f"(k_regs[15]), "f"(acc1_y_11));
                acc1_y_11 = _fma_786;
                float _fma_787;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_787) : "f"(S[48]), "f"(k_regs[16]), "f"(acc0_x_11));
                acc0_x_11 = _fma_787;
                float _fma_788;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_788) : "f"(S[49]), "f"(k_regs[17]), "f"(acc0_y_11));
                acc0_y_11 = _fma_788;
                float _fma_789;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_789) : "f"(S[50]), "f"(k_regs[18]), "f"(acc1_x_11));
                acc1_x_11 = _fma_789;
                float _fma_790;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_790) : "f"(S[51]), "f"(k_regs[19]), "f"(acc1_y_11));
                acc1_y_11 = _fma_790;
                float _fma_791;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_791) : "f"(S[52]), "f"(k_regs[20]), "f"(acc0_x_11));
                acc0_x_11 = _fma_791;
                float _fma_792;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_792) : "f"(S[53]), "f"(k_regs[21]), "f"(acc0_y_11));
                acc0_y_11 = _fma_792;
                float _fma_793;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_793) : "f"(S[54]), "f"(k_regs[22]), "f"(acc1_x_11));
                acc1_x_11 = _fma_793;
                float _fma_794;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_794) : "f"(S[55]), "f"(k_regs[23]), "f"(acc1_y_11));
                acc1_y_11 = _fma_794;
                float _fma_795;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_795) : "f"(S[56]), "f"(k_regs[24]), "f"(acc0_x_11));
                acc0_x_11 = _fma_795;
                float _fma_796;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_796) : "f"(S[57]), "f"(k_regs[25]), "f"(acc0_y_11));
                acc0_y_11 = _fma_796;
                float _fma_797;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_797) : "f"(S[58]), "f"(k_regs[26]), "f"(acc1_x_11));
                acc1_x_11 = _fma_797;
                float _fma_798;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_798) : "f"(S[59]), "f"(k_regs[27]), "f"(acc1_y_11));
                acc1_y_11 = _fma_798;
                float _fma_799;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_799) : "f"(S[60]), "f"(k_regs[28]), "f"(acc0_x_11));
                acc0_x_11 = _fma_799;
                float _fma_800;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_800) : "f"(S[61]), "f"(k_regs[29]), "f"(acc0_y_11));
                acc0_y_11 = _fma_800;
                float _fma_801;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_801) : "f"(S[62]), "f"(k_regs[30]), "f"(acc1_x_11));
                acc1_x_11 = _fma_801;
                float _fma_802;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_802) : "f"(S[63]), "f"(k_regs[31]), "f"(acc1_y_11));
                acc1_y_11 = _fma_802;
                float _add_803;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_803) : "f"(acc0_x_11), "f"(acc1_x_11));
                float _add_804;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_804) : "f"(acc0_y_11), "f"(acc1_y_11));
                float dot_11 = _add_803 + _add_804;
                float _shfl_xor_sync_805 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 1);
                dot_11 = dot_11 + _shfl_xor_sync_805;
                float _shfl_xor_sync_806 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 2);
                dot_11 = dot_11 + _shfl_xor_sync_806;
#else
                float2 acc0_11 = make_float2(0.0f, 0.0f);
                acc0_11 = fma_f32x2_rn_ftz(S2[16], k2[0], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[17], k2[1], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[18], k2[2], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[19], k2[3], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[20], k2[4], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[21], k2[5], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[22], k2[6], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[23], k2[7], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[24], k2[8], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[25], k2[9], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[26], k2[10], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[27], k2[11], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[28], k2[12], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[29], k2[13], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[30], k2[14], acc0_11);
                acc0_11 = fma_f32x2_rn_ftz(S2[31], k2[15], acc0_11);
                float dot_11 = acc0_11.x + acc0_11.y;
                float _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 1);
                dot_11 = dot_11 + _shfl_xor_sync_69;
                float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, dot_11, 2);
                dot_11 = dot_11 + _shfl_xor_sync_70;
#endif
                o4[1] = dot_11;
#if __CUDA_ARCH__ == 900
                float acc0_x_12 = 0.0f;
                float acc0_y_12 = 0.0f;
                float acc1_x_12 = 0.0f;
                float acc1_y_12 = 0.0f;
                float _fma_807;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_807) : "f"(S[64]), "f"(k_regs[0]), "f"(acc0_x_12));
                acc0_x_12 = _fma_807;
                float _fma_808;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_808) : "f"(S[65]), "f"(k_regs[1]), "f"(acc0_y_12));
                acc0_y_12 = _fma_808;
                float _fma_809;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_809) : "f"(S[66]), "f"(k_regs[2]), "f"(acc1_x_12));
                acc1_x_12 = _fma_809;
                float _fma_810;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_810) : "f"(S[67]), "f"(k_regs[3]), "f"(acc1_y_12));
                acc1_y_12 = _fma_810;
                float _fma_811;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_811) : "f"(S[68]), "f"(k_regs[4]), "f"(acc0_x_12));
                acc0_x_12 = _fma_811;
                float _fma_812;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_812) : "f"(S[69]), "f"(k_regs[5]), "f"(acc0_y_12));
                acc0_y_12 = _fma_812;
                float _fma_813;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_813) : "f"(S[70]), "f"(k_regs[6]), "f"(acc1_x_12));
                acc1_x_12 = _fma_813;
                float _fma_814;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_814) : "f"(S[71]), "f"(k_regs[7]), "f"(acc1_y_12));
                acc1_y_12 = _fma_814;
                float _fma_815;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_815) : "f"(S[72]), "f"(k_regs[8]), "f"(acc0_x_12));
                acc0_x_12 = _fma_815;
                float _fma_816;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_816) : "f"(S[73]), "f"(k_regs[9]), "f"(acc0_y_12));
                acc0_y_12 = _fma_816;
                float _fma_817;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_817) : "f"(S[74]), "f"(k_regs[10]), "f"(acc1_x_12));
                acc1_x_12 = _fma_817;
                float _fma_818;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_818) : "f"(S[75]), "f"(k_regs[11]), "f"(acc1_y_12));
                acc1_y_12 = _fma_818;
                float _fma_819;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_819) : "f"(S[76]), "f"(k_regs[12]), "f"(acc0_x_12));
                acc0_x_12 = _fma_819;
                float _fma_820;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_820) : "f"(S[77]), "f"(k_regs[13]), "f"(acc0_y_12));
                acc0_y_12 = _fma_820;
                float _fma_821;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_821) : "f"(S[78]), "f"(k_regs[14]), "f"(acc1_x_12));
                acc1_x_12 = _fma_821;
                float _fma_822;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_822) : "f"(S[79]), "f"(k_regs[15]), "f"(acc1_y_12));
                acc1_y_12 = _fma_822;
                float _fma_823;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_823) : "f"(S[80]), "f"(k_regs[16]), "f"(acc0_x_12));
                acc0_x_12 = _fma_823;
                float _fma_824;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_824) : "f"(S[81]), "f"(k_regs[17]), "f"(acc0_y_12));
                acc0_y_12 = _fma_824;
                float _fma_825;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_825) : "f"(S[82]), "f"(k_regs[18]), "f"(acc1_x_12));
                acc1_x_12 = _fma_825;
                float _fma_826;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_826) : "f"(S[83]), "f"(k_regs[19]), "f"(acc1_y_12));
                acc1_y_12 = _fma_826;
                float _fma_827;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_827) : "f"(S[84]), "f"(k_regs[20]), "f"(acc0_x_12));
                acc0_x_12 = _fma_827;
                float _fma_828;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_828) : "f"(S[85]), "f"(k_regs[21]), "f"(acc0_y_12));
                acc0_y_12 = _fma_828;
                float _fma_829;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_829) : "f"(S[86]), "f"(k_regs[22]), "f"(acc1_x_12));
                acc1_x_12 = _fma_829;
                float _fma_830;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_830) : "f"(S[87]), "f"(k_regs[23]), "f"(acc1_y_12));
                acc1_y_12 = _fma_830;
                float _fma_831;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_831) : "f"(S[88]), "f"(k_regs[24]), "f"(acc0_x_12));
                acc0_x_12 = _fma_831;
                float _fma_832;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_832) : "f"(S[89]), "f"(k_regs[25]), "f"(acc0_y_12));
                acc0_y_12 = _fma_832;
                float _fma_833;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_833) : "f"(S[90]), "f"(k_regs[26]), "f"(acc1_x_12));
                acc1_x_12 = _fma_833;
                float _fma_834;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_834) : "f"(S[91]), "f"(k_regs[27]), "f"(acc1_y_12));
                acc1_y_12 = _fma_834;
                float _fma_835;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_835) : "f"(S[92]), "f"(k_regs[28]), "f"(acc0_x_12));
                acc0_x_12 = _fma_835;
                float _fma_836;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_836) : "f"(S[93]), "f"(k_regs[29]), "f"(acc0_y_12));
                acc0_y_12 = _fma_836;
                float _fma_837;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_837) : "f"(S[94]), "f"(k_regs[30]), "f"(acc1_x_12));
                acc1_x_12 = _fma_837;
                float _fma_838;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_838) : "f"(S[95]), "f"(k_regs[31]), "f"(acc1_y_12));
                acc1_y_12 = _fma_838;
                float _add_839;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_839) : "f"(acc0_x_12), "f"(acc1_x_12));
                float _add_840;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_840) : "f"(acc0_y_12), "f"(acc1_y_12));
                float dot_12 = _add_839 + _add_840;
                float _shfl_xor_sync_841 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 1);
                dot_12 = dot_12 + _shfl_xor_sync_841;
                float _shfl_xor_sync_842 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 2);
                dot_12 = dot_12 + _shfl_xor_sync_842;
#else
                float2 acc0_12 = make_float2(0.0f, 0.0f);
                acc0_12 = fma_f32x2_rn_ftz(S2[32], k2[0], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[33], k2[1], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[34], k2[2], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[35], k2[3], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[36], k2[4], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[37], k2[5], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[38], k2[6], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[39], k2[7], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[40], k2[8], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[41], k2[9], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[42], k2[10], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[43], k2[11], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[44], k2[12], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[45], k2[13], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[46], k2[14], acc0_12);
                acc0_12 = fma_f32x2_rn_ftz(S2[47], k2[15], acc0_12);
                float dot_12 = acc0_12.x + acc0_12.y;
                float _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 1);
                dot_12 = dot_12 + _shfl_xor_sync_71;
                float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, dot_12, 2);
                dot_12 = dot_12 + _shfl_xor_sync_72;
#endif
                o4[2] = dot_12;
#if __CUDA_ARCH__ == 900
                float acc0_x_13 = 0.0f;
                float acc0_y_13 = 0.0f;
                float acc1_x_13 = 0.0f;
                float acc1_y_13 = 0.0f;
                float _fma_843;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_843) : "f"(S[96]), "f"(k_regs[0]), "f"(acc0_x_13));
                acc0_x_13 = _fma_843;
                float _fma_844;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_844) : "f"(S[97]), "f"(k_regs[1]), "f"(acc0_y_13));
                acc0_y_13 = _fma_844;
                float _fma_845;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_845) : "f"(S[98]), "f"(k_regs[2]), "f"(acc1_x_13));
                acc1_x_13 = _fma_845;
                float _fma_846;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_846) : "f"(S[99]), "f"(k_regs[3]), "f"(acc1_y_13));
                acc1_y_13 = _fma_846;
                float _fma_847;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_847) : "f"(S[100]), "f"(k_regs[4]), "f"(acc0_x_13));
                acc0_x_13 = _fma_847;
                float _fma_848;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_848) : "f"(S[101]), "f"(k_regs[5]), "f"(acc0_y_13));
                acc0_y_13 = _fma_848;
                float _fma_849;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_849) : "f"(S[102]), "f"(k_regs[6]), "f"(acc1_x_13));
                acc1_x_13 = _fma_849;
                float _fma_850;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_850) : "f"(S[103]), "f"(k_regs[7]), "f"(acc1_y_13));
                acc1_y_13 = _fma_850;
                float _fma_851;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_851) : "f"(S[104]), "f"(k_regs[8]), "f"(acc0_x_13));
                acc0_x_13 = _fma_851;
                float _fma_852;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_852) : "f"(S[105]), "f"(k_regs[9]), "f"(acc0_y_13));
                acc0_y_13 = _fma_852;
                float _fma_853;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_853) : "f"(S[106]), "f"(k_regs[10]), "f"(acc1_x_13));
                acc1_x_13 = _fma_853;
                float _fma_854;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_854) : "f"(S[107]), "f"(k_regs[11]), "f"(acc1_y_13));
                acc1_y_13 = _fma_854;
                float _fma_855;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_855) : "f"(S[108]), "f"(k_regs[12]), "f"(acc0_x_13));
                acc0_x_13 = _fma_855;
                float _fma_856;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_856) : "f"(S[109]), "f"(k_regs[13]), "f"(acc0_y_13));
                acc0_y_13 = _fma_856;
                float _fma_857;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_857) : "f"(S[110]), "f"(k_regs[14]), "f"(acc1_x_13));
                acc1_x_13 = _fma_857;
                float _fma_858;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_858) : "f"(S[111]), "f"(k_regs[15]), "f"(acc1_y_13));
                acc1_y_13 = _fma_858;
                float _fma_859;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_859) : "f"(S[112]), "f"(k_regs[16]), "f"(acc0_x_13));
                acc0_x_13 = _fma_859;
                float _fma_860;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_860) : "f"(S[113]), "f"(k_regs[17]), "f"(acc0_y_13));
                acc0_y_13 = _fma_860;
                float _fma_861;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_861) : "f"(S[114]), "f"(k_regs[18]), "f"(acc1_x_13));
                acc1_x_13 = _fma_861;
                float _fma_862;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_862) : "f"(S[115]), "f"(k_regs[19]), "f"(acc1_y_13));
                acc1_y_13 = _fma_862;
                float _fma_863;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_863) : "f"(S[116]), "f"(k_regs[20]), "f"(acc0_x_13));
                acc0_x_13 = _fma_863;
                float _fma_864;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_864) : "f"(S[117]), "f"(k_regs[21]), "f"(acc0_y_13));
                acc0_y_13 = _fma_864;
                float _fma_865;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_865) : "f"(S[118]), "f"(k_regs[22]), "f"(acc1_x_13));
                acc1_x_13 = _fma_865;
                float _fma_866;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_866) : "f"(S[119]), "f"(k_regs[23]), "f"(acc1_y_13));
                acc1_y_13 = _fma_866;
                float _fma_867;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_867) : "f"(S[120]), "f"(k_regs[24]), "f"(acc0_x_13));
                acc0_x_13 = _fma_867;
                float _fma_868;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_868) : "f"(S[121]), "f"(k_regs[25]), "f"(acc0_y_13));
                acc0_y_13 = _fma_868;
                float _fma_869;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_869) : "f"(S[122]), "f"(k_regs[26]), "f"(acc1_x_13));
                acc1_x_13 = _fma_869;
                float _fma_870;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_870) : "f"(S[123]), "f"(k_regs[27]), "f"(acc1_y_13));
                acc1_y_13 = _fma_870;
                float _fma_871;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_871) : "f"(S[124]), "f"(k_regs[28]), "f"(acc0_x_13));
                acc0_x_13 = _fma_871;
                float _fma_872;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_872) : "f"(S[125]), "f"(k_regs[29]), "f"(acc0_y_13));
                acc0_y_13 = _fma_872;
                float _fma_873;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_873) : "f"(S[126]), "f"(k_regs[30]), "f"(acc1_x_13));
                acc1_x_13 = _fma_873;
                float _fma_874;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_874) : "f"(S[127]), "f"(k_regs[31]), "f"(acc1_y_13));
                acc1_y_13 = _fma_874;
                float _add_875;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_875) : "f"(acc0_x_13), "f"(acc1_x_13));
                float _add_876;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_876) : "f"(acc0_y_13), "f"(acc1_y_13));
                float dot_13 = _add_875 + _add_876;
                float _shfl_xor_sync_877 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 1);
                dot_13 = dot_13 + _shfl_xor_sync_877;
                float _shfl_xor_sync_878 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 2);
                dot_13 = dot_13 + _shfl_xor_sync_878;
#else
                float2 acc0_13 = make_float2(0.0f, 0.0f);
                acc0_13 = fma_f32x2_rn_ftz(S2[48], k2[0], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[49], k2[1], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[50], k2[2], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[51], k2[3], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[52], k2[4], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[53], k2[5], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[54], k2[6], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[55], k2[7], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[56], k2[8], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[57], k2[9], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[58], k2[10], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[59], k2[11], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[60], k2[12], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[61], k2[13], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[62], k2[14], acc0_13);
                acc0_13 = fma_f32x2_rn_ftz(S2[63], k2[15], acc0_13);
                float dot_13 = acc0_13.x + acc0_13.y;
                float _shfl_xor_sync_73 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 1);
                dot_13 = dot_13 + _shfl_xor_sync_73;
                float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, dot_13, 2);
                dot_13 = dot_13 + _shfl_xor_sync_74;
#endif
                o4[3] = dot_13;
                if (u == 0) {
                    long long out_index_1 = (long long)n * out_stride_p0 + (long long)t_2 * out_stride_p1 + (long long)h * out_stride_p2;
                    alignas(8) unsigned int packed_1[2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 0], o4[_lp*2+1 + 0]));
                        packed_1[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 2], o4[_lp*2+1 + 2]));
                        packed_1[_lp + 1] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<int2*>(out + (out_index_1 + (long long)row0))[0] = reinterpret_cast<int2*>(packed_1)[0];
                }
            }
        }
        if (write_state_slot_valid != 0) {
            if (disable_state_update == 0) {
                if (use_ssm_state_indices == 0) {
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[0];
                    r_h[1] = S[1];
                    r_h[2] = S[2];
                    r_h[3] = S[3];
#else
                    r_h[0] = S2[0].x;
                    r_h[1] = S2[0].y;
                    r_h[2] = S2[1].x;
                    r_h[3] = S2[1].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[4];
                    r_h[1] = S[5];
                    r_h[2] = S[6];
                    r_h[3] = S[7];
#else
                    r_h[0] = S2[2].x;
                    r_h[1] = S2[2].y;
                    r_h[2] = S2[3].x;
                    r_h[3] = S2[3].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 16ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[8];
                    r_h[1] = S[9];
                    r_h[2] = S[10];
                    r_h[3] = S[11];
#else
                    r_h[0] = S2[4].x;
                    r_h[1] = S2[4].y;
                    r_h[2] = S2[5].x;
                    r_h[3] = S2[5].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 32ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[12];
                    r_h[1] = S[13];
                    r_h[2] = S[14];
                    r_h[3] = S[15];
#else
                    r_h[0] = S2[6].x;
                    r_h[1] = S2[6].y;
                    r_h[2] = S2[7].x;
                    r_h[3] = S2[7].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 48ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[16];
                    r_h[1] = S[17];
                    r_h[2] = S[18];
                    r_h[3] = S[19];
#else
                    r_h[0] = S2[8].x;
                    r_h[1] = S2[8].y;
                    r_h[2] = S2[9].x;
                    r_h[3] = S2[9].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 64ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[20];
                    r_h[1] = S[21];
                    r_h[2] = S[22];
                    r_h[3] = S[23];
#else
                    r_h[0] = S2[10].x;
                    r_h[1] = S2[10].y;
                    r_h[2] = S2[11].x;
                    r_h[3] = S2[11].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 80ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[24];
                    r_h[1] = S[25];
                    r_h[2] = S[26];
                    r_h[3] = S[27];
#else
                    r_h[0] = S2[12].x;
                    r_h[1] = S2[12].y;
                    r_h[2] = S2[13].x;
                    r_h[3] = S2[13].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 96ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[28];
                    r_h[1] = S[29];
                    r_h[2] = S[30];
                    r_h[3] = S[31];
#else
                    r_h[0] = S2[14].x;
                    r_h[1] = S2[14].y;
                    r_h[2] = S2[15].x;
                    r_h[3] = S2[15].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 112ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[32];
                    r_h[1] = S[33];
                    r_h[2] = S[34];
                    r_h[3] = S[35];
#else
                    r_h[0] = S2[16].x;
                    r_h[1] = S2[16].y;
                    r_h[2] = S2[17].x;
                    r_h[3] = S2[17].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[36];
                    r_h[1] = S[37];
                    r_h[2] = S[38];
                    r_h[3] = S[39];
#else
                    r_h[0] = S2[18].x;
                    r_h[1] = S2[18].y;
                    r_h[2] = S2[19].x;
                    r_h[3] = S2[19].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 16ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[40];
                    r_h[1] = S[41];
                    r_h[2] = S[42];
                    r_h[3] = S[43];
#else
                    r_h[0] = S2[20].x;
                    r_h[1] = S2[20].y;
                    r_h[2] = S2[21].x;
                    r_h[3] = S2[21].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 32ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[44];
                    r_h[1] = S[45];
                    r_h[2] = S[46];
                    r_h[3] = S[47];
#else
                    r_h[0] = S2[22].x;
                    r_h[1] = S2[22].y;
                    r_h[2] = S2[23].x;
                    r_h[3] = S2[23].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 48ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[48];
                    r_h[1] = S[49];
                    r_h[2] = S[50];
                    r_h[3] = S[51];
#else
                    r_h[0] = S2[24].x;
                    r_h[1] = S2[24].y;
                    r_h[2] = S2[25].x;
                    r_h[3] = S2[25].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 64ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[52];
                    r_h[1] = S[53];
                    r_h[2] = S[54];
                    r_h[3] = S[55];
#else
                    r_h[0] = S2[26].x;
                    r_h[1] = S2[26].y;
                    r_h[2] = S2[27].x;
                    r_h[3] = S2[27].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 80ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[56];
                    r_h[1] = S[57];
                    r_h[2] = S[58];
                    r_h[3] = S[59];
#else
                    r_h[0] = S2[28].x;
                    r_h[1] = S2[28].y;
                    r_h[2] = S2[29].x;
                    r_h[3] = S2[29].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 96ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[60];
                    r_h[1] = S[61];
                    r_h[2] = S[62];
                    r_h[3] = S[63];
#else
                    r_h[0] = S2[30].x;
                    r_h[1] = S2[30].y;
                    r_h[2] = S2[31].x;
                    r_h[3] = S2[31].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + state_stride_p2 + 112ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[64];
                    r_h[1] = S[65];
                    r_h[2] = S[66];
                    r_h[3] = S[67];
#else
                    r_h[0] = S2[32].x;
                    r_h[1] = S2[32].y;
                    r_h[2] = S2[33].x;
                    r_h[3] = S2[33].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[68];
                    r_h[1] = S[69];
                    r_h[2] = S[70];
                    r_h[3] = S[71];
#else
                    r_h[0] = S2[34].x;
                    r_h[1] = S2[34].y;
                    r_h[2] = S2[35].x;
                    r_h[3] = S2[35].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 16ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[72];
                    r_h[1] = S[73];
                    r_h[2] = S[74];
                    r_h[3] = S[75];
#else
                    r_h[0] = S2[36].x;
                    r_h[1] = S2[36].y;
                    r_h[2] = S2[37].x;
                    r_h[3] = S2[37].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 32ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[76];
                    r_h[1] = S[77];
                    r_h[2] = S[78];
                    r_h[3] = S[79];
#else
                    r_h[0] = S2[38].x;
                    r_h[1] = S2[38].y;
                    r_h[2] = S2[39].x;
                    r_h[3] = S2[39].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 48ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[80];
                    r_h[1] = S[81];
                    r_h[2] = S[82];
                    r_h[3] = S[83];
#else
                    r_h[0] = S2[40].x;
                    r_h[1] = S2[40].y;
                    r_h[2] = S2[41].x;
                    r_h[3] = S2[41].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 64ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[84];
                    r_h[1] = S[85];
                    r_h[2] = S[86];
                    r_h[3] = S[87];
#else
                    r_h[0] = S2[42].x;
                    r_h[1] = S2[42].y;
                    r_h[2] = S2[43].x;
                    r_h[3] = S2[43].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 80ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[88];
                    r_h[1] = S[89];
                    r_h[2] = S[90];
                    r_h[3] = S[91];
#else
                    r_h[0] = S2[44].x;
                    r_h[1] = S2[44].y;
                    r_h[2] = S2[45].x;
                    r_h[3] = S2[45].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 96ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[92];
                    r_h[1] = S[93];
                    r_h[2] = S[94];
                    r_h[3] = S[95];
#else
                    r_h[0] = S2[46].x;
                    r_h[1] = S2[46].y;
                    r_h[2] = S2[47].x;
                    r_h[3] = S2[47].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 2ll * state_stride_p2 + 112ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[96];
                    r_h[1] = S[97];
                    r_h[2] = S[98];
                    r_h[3] = S[99];
#else
                    r_h[0] = S2[48].x;
                    r_h[1] = S2[48].y;
                    r_h[2] = S2[49].x;
                    r_h[3] = S2[49].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[100];
                    r_h[1] = S[101];
                    r_h[2] = S[102];
                    r_h[3] = S[103];
#else
                    r_h[0] = S2[50].x;
                    r_h[1] = S2[50].y;
                    r_h[2] = S2[51].x;
                    r_h[3] = S2[51].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 16ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[104];
                    r_h[1] = S[105];
                    r_h[2] = S[106];
                    r_h[3] = S[107];
#else
                    r_h[0] = S2[52].x;
                    r_h[1] = S2[52].y;
                    r_h[2] = S2[53].x;
                    r_h[3] = S2[53].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 32ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[108];
                    r_h[1] = S[109];
                    r_h[2] = S[110];
                    r_h[3] = S[111];
#else
                    r_h[0] = S2[54].x;
                    r_h[1] = S2[54].y;
                    r_h[2] = S2[55].x;
                    r_h[3] = S2[55].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 48ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[112];
                    r_h[1] = S[113];
                    r_h[2] = S[114];
                    r_h[3] = S[115];
#else
                    r_h[0] = S2[56].x;
                    r_h[1] = S2[56].y;
                    r_h[2] = S2[57].x;
                    r_h[3] = S2[57].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 64ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[116];
                    r_h[1] = S[117];
                    r_h[2] = S[118];
                    r_h[3] = S[119];
#else
                    r_h[0] = S2[58].x;
                    r_h[1] = S2[58].y;
                    r_h[2] = S2[59].x;
                    r_h[3] = S2[59].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 80ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[120];
                    r_h[1] = S[121];
                    r_h[2] = S[122];
                    r_h[3] = S[123];
#else
                    r_h[0] = S2[60].x;
                    r_h[1] = S2[60].y;
                    r_h[2] = S2[61].x;
                    r_h[3] = S2[61].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 96ll) = _v4;
                    }
#if __CUDA_ARCH__ == 900
                    r_h[0] = S[124];
                    r_h[1] = S[125];
                    r_h[2] = S[126];
                    r_h[3] = S[127];
#else
                    r_h[0] = S2[62].x;
                    r_h[1] = S2[62].y;
                    r_h[2] = S2[63].x;
                    r_h[3] = S2[63].y;
#endif
                    {
                        float4 _v4 = make_float4(r_h[0 + 0], r_h[0 + 1], r_h[0 + 2], r_h[0 + 3]);
                        *reinterpret_cast<float4*>(state + write_rows_base + 3ll * state_stride_p2 + 112ll) = _v4;
                    }
                }
            }
        }
    }
}

} // extern "C"
