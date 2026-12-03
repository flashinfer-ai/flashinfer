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

#define LAUNCH_MIN_BLOCKS 1

#include <math_constants.h>

__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

__device__ __forceinline__ float mul_f32_rn_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_f32_rz_noftz(float a, float b) {
    float r;
    asm("mul.rz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_gdp_04f3afb0aadb604df670(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, __half* __restrict__ state, float* __restrict__ A_log, __nv_bfloat16* __restrict__ a, float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ out, int* __restrict__ initial_state_indices, int* __restrict__ output_state_indices, int* __restrict__ ssm_state_indices, long long* __restrict__ rand_seed, CakeFastDivmod heads, int num_tokens, float scale, float lower_bound, int disable_state_update, int use_ssm_state_indices, int philox_rounds, long long state_size_p0, long long state_stride_p1, long long state_stride_p2, long long state_stride_p0, long long k_stride_p0, long long k_stride_p1, long long k_stride_p2, long long v_stride_p0, long long v_stride_p1, long long v_stride_p2, long long b_stride_p0, long long b_stride_p1, long long b_stride_p2, long long q_stride_p0, long long q_stride_p1, long long q_stride_p2, long long a_stride_p0, long long a_stride_p1, long long a_stride_p2, long long ssm_state_indices_stride_p0, long long ssm_state_indices_stride_p1, long long out_stride_p0, long long out_stride_p1, long long out_stride_p2)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    float* sK = reinterpret_cast<float*>(smem_raw + 0);
    const int sK_addr = smem + 0;
    float* sQ = reinterpret_cast<float*>(smem_raw + 7680);
    const int sQ_addr = smem + 7680;
    float* sV = reinterpret_cast<float*>(smem_raw + 10240);
    const int sV_addr = smem + 10240;
    float* sAlpha = reinterpret_cast<float*>(smem_raw + 14080);
    const int sAlpha_addr = smem + 14080;
    float* sBeta = reinterpret_cast<float*>(smem_raw + 14100);
    const int sBeta_addr = smem + 14100;
    int* sSsm = reinterpret_cast<int*>(smem_raw + 14160);
    const int sSsm_addr = smem + 14160;

    // === Task calls (declaration order) ===
    uint32_t _fast_div_q_0 = (heads.divisor != 1) ? (__umulhi((uint32_t)((unsigned int)blockIdx.x), heads.multiplier) >> heads.shift_right) : (uint32_t)((unsigned int)blockIdx.x);
    uint32_t _fast_div_r_0 = (uint32_t)((unsigned int)blockIdx.x) - _fast_div_q_0 * (uint32_t)(heads.divisor);
    int n = (int)_fast_div_q_0;
    int h = (int)_fast_div_r_0;
    int tid_0 = tid;
    int lane_local = lane;
    int warp_local = warp;
    int q_warp_local = warp_local;
    int u = tid_0 - tid_0 / 8 * 8;
    int g = tid_0 / 8;
    int row0 = g * 2;
    unsigned int lane_byte = (unsigned int)(u * 16);
    unsigned int group_byte = (unsigned int)(g * 8);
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
    int steps = 15;
    unsigned int seed_lo = 0;
    unsigned int seed_hi = 0;
    if (philox_rounds != 0) {
        long long seed_value = *rand_seed;
        seed_lo = (unsigned int)seed_value;
        seed_hi = (unsigned int)(seed_value >> 32ll);
    }
    long long read_slot_head = (long long)read_state_slot_raw * state_stride_p0 + (long long)h * state_stride_p1;
    alignas(8) float r_q[4];
    alignas(8) float r_k[4];
    alignas(8) float bk[8];
    alignas(8) float bv[4];
    alignas(8) float bb[2];
    int bm0_0 = warp_local;
    int bm_0 = bm0_0;
    long long bki_0 = (long long)n * k_stride_p0 + (long long)bm_0 * k_stride_p1 + (long long)h * k_stride_p2;
    {
        uint2 _vld_0;
        _vld_0 = *reinterpret_cast<const uint2*>(k + bki_0 + (long long)k_col0);
        uint32_t* _vpairs_0 = reinterpret_cast<uint32_t*>(&_vld_0);
        #pragma unroll
        for (int _pair = 0; _pair < 2; _pair++) {
            (&bk[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_0[_pair]) << 16);
            (&bk[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_0[_pair]) & 0xffff0000u);
        }
    }
    long long bvi_0 = (long long)n * v_stride_p0 + (long long)bm_0 * v_stride_p1 + (long long)h * v_stride_p2;
    int bvc_0 = lane_local * 2;
    bv[0] = (float)v[bvi_0 + (long long)bvc_0];
    bv[1] = (float)v[bvi_0 + (long long)bvc_0 + 1ll];
    long long bbi_0 = (long long)n * b_stride_p0 + (long long)bm_0 * b_stride_p1 + (long long)h * b_stride_p2;
    bb[0] = (float)b[bbi_0];
    int bm0_1 = 8 + warp_local;
    int bm_1 = ((bm0_1) < (steps - 1) ? (bm0_1) : (steps - 1));
    long long bki_1 = (long long)n * k_stride_p0 + (long long)bm_1 * k_stride_p1 + (long long)h * k_stride_p2;
    {
        uint2 _vld_1;
        _vld_1 = *reinterpret_cast<const uint2*>(k + bki_1 + (long long)k_col0);
        uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1);
        #pragma unroll
        for (int _pair = 0; _pair < 2; _pair++) {
            (&bk[4 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) << 16);
            (&bk[4 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) & 0xffff0000u);
        }
    }
    long long bvi_1 = (long long)n * v_stride_p0 + (long long)bm_1 * v_stride_p1 + (long long)h * v_stride_p2;
    int bvc_1 = lane_local * 2;
    bv[2] = (float)v[bvi_1 + (long long)bvc_1];
    bv[3] = (float)v[bvi_1 + (long long)bvc_1 + 1ll];
    long long bbi_1 = (long long)n * b_stride_p0 + (long long)bm_1 * b_stride_p1 + (long long)h * b_stride_p2;
    bb[1] = (float)b[bbi_1];
    alignas(8) float bq[4];
    alignas(8) float ba[3];
    int bt0_0 = warp_local;
    int bt_0 = ((bt0_0) < (num_tokens - 1) ? (bt0_0) : (num_tokens - 1));
    long long bqi_0 = (long long)n * q_stride_p0 + (long long)bt_0 * q_stride_p1 + (long long)h * q_stride_p2;
    {
        uint2 _vld_2;
        _vld_2 = *reinterpret_cast<const uint2*>(q + bqi_0 + (long long)k_col0);
        uint32_t* _vpairs_2 = reinterpret_cast<uint32_t*>(&_vld_2);
        #pragma unroll
        for (int _pair = 0; _pair < 2; _pair++) {
            (&bq[0 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) << 16);
            (&bq[0 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) & 0xffff0000u);
        }
    }
    long long bgi_0 = (long long)n * a_stride_p0 + (long long)bt_0 * a_stride_p1 + (long long)h * a_stride_p2;
    ba[0] = (float)a[bgi_0];
    ba[1] = dt_bias[h];
    ba[2] = A_log[h];
    if (read_state_slot_valid != 0) {
        alignas(8) float S[32];
        alignas(8) float k_regs[16];
        alignas(8) float v_regs[4];
        alignas(8) float o4[4];
        alignas(8) unsigned int h_words[2];
        alignas(8) unsigned int h_noise[16];
        {
            uint2 _vld_3;
            _vld_3 = *reinterpret_cast<const uint2*>(state + read_rows_base);
            uint32_t* _vpairs_3 = reinterpret_cast<uint32_t*>(&_vld_3);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[0 + _pair * 2]))
                    : "r"(_vpairs_3[_pair]));
            }
        }
        {
            uint2 _vld_4;
            _vld_4 = *reinterpret_cast<const uint2*>(state + read_rows_base + 32ll);
            uint32_t* _vpairs_4 = reinterpret_cast<uint32_t*>(&_vld_4);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[4 + _pair * 2]))
                    : "r"(_vpairs_4[_pair]));
            }
        }
        {
            uint2 _vld_5;
            _vld_5 = *reinterpret_cast<const uint2*>(state + read_rows_base + 64ll);
            uint32_t* _vpairs_5 = reinterpret_cast<uint32_t*>(&_vld_5);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[8 + _pair * 2]))
                    : "r"(_vpairs_5[_pair]));
            }
        }
        {
            uint2 _vld_6;
            _vld_6 = *reinterpret_cast<const uint2*>(state + read_rows_base + 96ll);
            uint32_t* _vpairs_6 = reinterpret_cast<uint32_t*>(&_vld_6);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[12 + _pair * 2]))
                    : "r"(_vpairs_6[_pair]));
            }
        }
        {
            uint2 _vld_7;
            _vld_7 = *reinterpret_cast<const uint2*>(state + read_rows_base + state_stride_p2);
            uint32_t* _vpairs_7 = reinterpret_cast<uint32_t*>(&_vld_7);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[16 + _pair * 2]))
                    : "r"(_vpairs_7[_pair]));
            }
        }
        {
            uint2 _vld_8;
            _vld_8 = *reinterpret_cast<const uint2*>(state + read_rows_base + state_stride_p2 + 32ll);
            uint32_t* _vpairs_8 = reinterpret_cast<uint32_t*>(&_vld_8);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[20 + _pair * 2]))
                    : "r"(_vpairs_8[_pair]));
            }
        }
        {
            uint2 _vld_9;
            _vld_9 = *reinterpret_cast<const uint2*>(state + read_rows_base + state_stride_p2 + 64ll);
            uint32_t* _vpairs_9 = reinterpret_cast<uint32_t*>(&_vld_9);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[24 + _pair * 2]))
                    : "r"(_vpairs_9[_pair]));
            }
        }
        {
            uint2 _vld_10;
            _vld_10 = *reinterpret_cast<const uint2*>(state + read_rows_base + state_stride_p2 + 96ll);
            uint32_t* _vpairs_10 = reinterpret_cast<uint32_t*>(&_vld_10);
            #pragma unroll
            for (int _pair = 0; _pair < 2; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&S[28 + _pair * 2]))
                    : "r"(_vpairs_10[_pair]));
            }
        }
        int fm_0 = warp_local;
        float x0_x = bk[0];
        float x0_y = bk[1];
        float x1_x = bk[2];
        float x1_y = bk[3];
        float sum_x;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_x) : "f"(x0_x), "f"(x0_x), "f"(0.0f));
        float sum_y;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_y) : "f"(x0_y), "f"(x0_y), "f"(0.0f));
        float _fma_11;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_11) : "f"(x1_x), "f"(x1_x), "f"(sum_x));
        sum_x = _fma_11;
        float _fma_12;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_12) : "f"(x1_y), "f"(x1_y), "f"(sum_y));
        sum_y = _fma_12;
        sum_x = sum_x + sum_y;
        float _warp_reduce_13 = sum_x;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            _warp_reduce_13 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_13, offset);
        float norm = rsqrtf(_warp_reduce_13 + 1e-06f);
        x0_x = mul_f32_rn_ftz(x0_x, norm);
        x0_y = mul_f32_rn_ftz(x0_y, norm);
        x1_x = mul_f32_rn_ftz(x1_x, norm);
        x1_y = mul_f32_rn_ftz(x1_y, norm);
        sK[fm_0 * 128 + k_col0] = x0_x;
        sK[fm_0 * 128 + k_col0 + 1] = x0_y;
        sK[fm_0 * 128 + k_col0 + 2] = x1_x;
        sK[fm_0 * 128 + k_col0 + 3] = x1_y;
        int v_col = lane_local * 2;
        sV[fm_0 * 64 + v_col] = bv[0];
        sV[fm_0 * 64 + v_col + 1] = bv[1];
        if (lane_local == 0) {
            float _exp_15 = __expf(-bb[0]);
            float _rcp_14 = approx_rcp(1.0f + _exp_15);
            sBeta[fm_0] = _rcp_14;
        }
        int fm_1 = 8 + warp_local;
        if (fm_1 < steps) {
            float x0_x_0 = bk[4];
            float x0_y_0 = bk[5];
            float x1_x_0 = bk[6];
            float x1_y_0 = bk[7];
            float sum_x_0;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_x_0) : "f"(x0_x_0), "f"(x0_x_0), "f"(0.0f));
            float sum_y_0;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_y_0) : "f"(x0_y_0), "f"(x0_y_0), "f"(0.0f));
            float _fma_16;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_16) : "f"(x1_x_0), "f"(x1_x_0), "f"(sum_x_0));
            sum_x_0 = _fma_16;
            float _fma_17;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_17) : "f"(x1_y_0), "f"(x1_y_0), "f"(sum_y_0));
            sum_y_0 = _fma_17;
            sum_x_0 = sum_x_0 + sum_y_0;
            float _warp_reduce_18 = sum_x_0;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                _warp_reduce_18 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_18, offset);
            float norm_0 = rsqrtf(_warp_reduce_18 + 1e-06f);
            x0_x_0 = mul_f32_rn_ftz(x0_x_0, norm_0);
            x0_y_0 = mul_f32_rn_ftz(x0_y_0, norm_0);
            x1_x_0 = mul_f32_rn_ftz(x1_x_0, norm_0);
            x1_y_0 = mul_f32_rn_ftz(x1_y_0, norm_0);
            sK[fm_1 * 128 + k_col0] = x0_x_0;
            sK[fm_1 * 128 + k_col0 + 1] = x0_y_0;
            sK[fm_1 * 128 + k_col0 + 2] = x1_x_0;
            sK[fm_1 * 128 + k_col0 + 3] = x1_y_0;
            int v_col_0 = lane_local * 2;
            sV[fm_1 * 64 + v_col_0] = bv[2];
            sV[fm_1 * 64 + v_col_0 + 1] = bv[3];
            if (lane_local == 0) {
                float _exp_20 = __expf(-bb[1]);
                float _rcp_19 = approx_rcp(1.0f + _exp_20);
                sBeta[fm_1] = _rcp_19;
            }
        }
        int ft_0 = warp_local;
        if (ft_0 < num_tokens) {
            float x0_x_1 = bq[0];
            float x0_y_1 = bq[1];
            float x1_x_1 = bq[2];
            float x1_y_1 = bq[3];
            float sum_x_1;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_x_1) : "f"(x0_x_1), "f"(x0_x_1), "f"(0.0f));
            float sum_y_1;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(sum_y_1) : "f"(x0_y_1), "f"(x0_y_1), "f"(0.0f));
            float _fma_21;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_21) : "f"(x1_x_1), "f"(x1_x_1), "f"(sum_x_1));
            sum_x_1 = _fma_21;
            float _fma_22;
            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_22) : "f"(x1_y_1), "f"(x1_y_1), "f"(sum_y_1));
            sum_y_1 = _fma_22;
            sum_x_1 = sum_x_1 + sum_y_1;
            float _warp_reduce_23 = sum_x_1;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                _warp_reduce_23 += __shfl_xor_sync(0xFFFFFFFF, _warp_reduce_23, offset);
            float norm_1 = rsqrtf(_warp_reduce_23 + 1e-06f);
            norm_1 = norm_1 * scale;
            x0_x_1 = mul_f32_rn_ftz(x0_x_1, norm_1);
            x0_y_1 = mul_f32_rn_ftz(x0_y_1, norm_1);
            x1_x_1 = mul_f32_rn_ftz(x1_x_1, norm_1);
            x1_y_1 = mul_f32_rn_ftz(x1_y_1, norm_1);
            sQ[ft_0 * 128 + k_col0] = x0_x_1;
            sQ[ft_0 * 128 + k_col0 + 1] = x0_y_1;
            sQ[ft_0 * 128 + k_col0 + 2] = x1_x_1;
            sQ[ft_0 * 128 + k_col0 + 3] = x1_y_1;
            if (lane_local == 0) {
                float xv = ba[0] + ba[1];
                float softplus_x = xv;
                if (xv <= 20.0f) {
                    float _exp_25 = __expf(xv);
                    float _log2_24;
                    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_24) : "f"(1.0f + _exp_25));
                    softplus_x = _log2_24 * 0.6931472f;
                }
                float _exp_26 = __expf(ba[2]);
                float g_log = -_exp_26 * softplus_x;
                float _max_27;
                asm("max.NaN.f32 %0, %1, %2;" : "=f"(_max_27) : "f"(g_log), "f"(lower_bound));
                g_log = _max_27;
                float _exp_28 = __expf(g_log);
                sAlpha[ft_0] = _exp_28;
                if (use_ssm_state_indices != 0) {
                    sSsm[ft_0] = ssm_state_indices[(long long)n * ssm_state_indices_stride_p0 + (long long)ft_0 * ssm_state_indices_stride_p1];
                }
                if (use_ssm_state_indices == 0) {
                    sSsm[ft_0] = -1;
                }
            }
        }
        __syncthreads();
        if (__builtin_expect(use_ssm_state_indices == 0, 1)) {
            #pragma unroll 1
            for (int t = 0; t < 5; t++) {
                float alpha = sAlpha[t];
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
                int m_0 = t * 3;
                unsigned int kbase_0 = sK_addr + (unsigned int)(m_0 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(kbase_0));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(kbase_0 + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(kbase_0 + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(kbase_0 + 384));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1]))
                    : "r"(sV_addr + (unsigned int)(m_0 * 256) + group_byte));
                float beta_0 = sBeta[m_0];
                float acc0_x = 0.0f;
                float acc0_y = 0.0f;
                float acc1_x = 0.0f;
                float acc1_y = 0.0f;
                float _fma_29;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_29) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x));
                acc0_x = _fma_29;
                float _fma_30;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_30) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y));
                acc0_y = _fma_30;
                float _fma_31;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_31) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x));
                acc1_x = _fma_31;
                float _fma_32;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_32) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y));
                acc1_y = _fma_32;
                float _fma_33;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_33) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x));
                acc0_x = _fma_33;
                float _fma_34;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_34) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y));
                acc0_y = _fma_34;
                float _fma_35;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_35) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x));
                acc1_x = _fma_35;
                float _fma_36;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_36) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y));
                acc1_y = _fma_36;
                float _fma_37;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_37) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x));
                acc0_x = _fma_37;
                float _fma_38;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_38) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y));
                acc0_y = _fma_38;
                float _fma_39;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_39) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x));
                acc1_x = _fma_39;
                float _fma_40;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_40) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y));
                acc1_y = _fma_40;
                float _fma_41;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_41) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x));
                acc0_x = _fma_41;
                float _fma_42;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_42) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y));
                acc0_y = _fma_42;
                float _fma_43;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_43) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x));
                acc1_x = _fma_43;
                float _fma_44;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_44) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y));
                acc1_y = _fma_44;
                float _add_45;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_45) : "f"(acc0_x), "f"(acc1_x));
                float _add_46;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_46) : "f"(acc0_y), "f"(acc1_y));
                float dot = _add_45 + _add_46;
                float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, dot, 1);
                dot = dot + _shfl_xor_sync_47;
                float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, dot, 2);
                dot = dot + _shfl_xor_sync_48;
                float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, dot, 4);
                dot = dot + _shfl_xor_sync_49;
                float vn_0 = (v_regs[0] - dot) * beta_0;
                float _fma_50;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_50) : "f"(k_regs[0]), "f"(vn_0), "f"(S[0]));
                S[0] = _fma_50;
                float _fma_51;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_51) : "f"(k_regs[1]), "f"(vn_0), "f"(S[1]));
                S[1] = _fma_51;
                float _fma_52;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_52) : "f"(k_regs[2]), "f"(vn_0), "f"(S[2]));
                S[2] = _fma_52;
                float _fma_53;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_53) : "f"(k_regs[3]), "f"(vn_0), "f"(S[3]));
                S[3] = _fma_53;
                float _fma_54;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_54) : "f"(k_regs[4]), "f"(vn_0), "f"(S[4]));
                S[4] = _fma_54;
                float _fma_55;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_55) : "f"(k_regs[5]), "f"(vn_0), "f"(S[5]));
                S[5] = _fma_55;
                float _fma_56;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_56) : "f"(k_regs[6]), "f"(vn_0), "f"(S[6]));
                S[6] = _fma_56;
                float _fma_57;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_57) : "f"(k_regs[7]), "f"(vn_0), "f"(S[7]));
                S[7] = _fma_57;
                float _fma_58;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_58) : "f"(k_regs[8]), "f"(vn_0), "f"(S[8]));
                S[8] = _fma_58;
                float _fma_59;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_59) : "f"(k_regs[9]), "f"(vn_0), "f"(S[9]));
                S[9] = _fma_59;
                float _fma_60;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_60) : "f"(k_regs[10]), "f"(vn_0), "f"(S[10]));
                S[10] = _fma_60;
                float _fma_61;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_61) : "f"(k_regs[11]), "f"(vn_0), "f"(S[11]));
                S[11] = _fma_61;
                float _fma_62;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_62) : "f"(k_regs[12]), "f"(vn_0), "f"(S[12]));
                S[12] = _fma_62;
                float _fma_63;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_63) : "f"(k_regs[13]), "f"(vn_0), "f"(S[13]));
                S[13] = _fma_63;
                float _fma_64;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_64) : "f"(k_regs[14]), "f"(vn_0), "f"(S[14]));
                S[14] = _fma_64;
                float _fma_65;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_65) : "f"(k_regs[15]), "f"(vn_0), "f"(S[15]));
                S[15] = _fma_65;
                float acc0_x_0 = 0.0f;
                float acc0_y_0 = 0.0f;
                float acc1_x_0 = 0.0f;
                float acc1_y_0 = 0.0f;
                float _fma_66;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_66) : "f"(S[16]), "f"(k_regs[0]), "f"(acc0_x_0));
                acc0_x_0 = _fma_66;
                float _fma_67;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_67) : "f"(S[17]), "f"(k_regs[1]), "f"(acc0_y_0));
                acc0_y_0 = _fma_67;
                float _fma_68;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_68) : "f"(S[18]), "f"(k_regs[2]), "f"(acc1_x_0));
                acc1_x_0 = _fma_68;
                float _fma_69;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_69) : "f"(S[19]), "f"(k_regs[3]), "f"(acc1_y_0));
                acc1_y_0 = _fma_69;
                float _fma_70;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_70) : "f"(S[20]), "f"(k_regs[4]), "f"(acc0_x_0));
                acc0_x_0 = _fma_70;
                float _fma_71;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_71) : "f"(S[21]), "f"(k_regs[5]), "f"(acc0_y_0));
                acc0_y_0 = _fma_71;
                float _fma_72;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_72) : "f"(S[22]), "f"(k_regs[6]), "f"(acc1_x_0));
                acc1_x_0 = _fma_72;
                float _fma_73;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_73) : "f"(S[23]), "f"(k_regs[7]), "f"(acc1_y_0));
                acc1_y_0 = _fma_73;
                float _fma_74;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_74) : "f"(S[24]), "f"(k_regs[8]), "f"(acc0_x_0));
                acc0_x_0 = _fma_74;
                float _fma_75;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_75) : "f"(S[25]), "f"(k_regs[9]), "f"(acc0_y_0));
                acc0_y_0 = _fma_75;
                float _fma_76;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_76) : "f"(S[26]), "f"(k_regs[10]), "f"(acc1_x_0));
                acc1_x_0 = _fma_76;
                float _fma_77;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_77) : "f"(S[27]), "f"(k_regs[11]), "f"(acc1_y_0));
                acc1_y_0 = _fma_77;
                float _fma_78;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_78) : "f"(S[28]), "f"(k_regs[12]), "f"(acc0_x_0));
                acc0_x_0 = _fma_78;
                float _fma_79;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_79) : "f"(S[29]), "f"(k_regs[13]), "f"(acc0_y_0));
                acc0_y_0 = _fma_79;
                float _fma_80;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_80) : "f"(S[30]), "f"(k_regs[14]), "f"(acc1_x_0));
                acc1_x_0 = _fma_80;
                float _fma_81;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_81) : "f"(S[31]), "f"(k_regs[15]), "f"(acc1_y_0));
                acc1_y_0 = _fma_81;
                float _add_82;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_82) : "f"(acc0_x_0), "f"(acc1_x_0));
                float _add_83;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_83) : "f"(acc0_y_0), "f"(acc1_y_0));
                float dot_0 = _add_82 + _add_83;
                float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 1);
                dot_0 = dot_0 + _shfl_xor_sync_84;
                float _shfl_xor_sync_85 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 2);
                dot_0 = dot_0 + _shfl_xor_sync_85;
                float _shfl_xor_sync_86 = __shfl_xor_sync(0xFFFFFFFF, dot_0, 4);
                dot_0 = dot_0 + _shfl_xor_sync_86;
                float vn_1 = (v_regs[1] - dot_0) * beta_0;
                float _fma_87;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_87) : "f"(k_regs[0]), "f"(vn_1), "f"(S[16]));
                S[16] = _fma_87;
                float _fma_88;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_88) : "f"(k_regs[1]), "f"(vn_1), "f"(S[17]));
                S[17] = _fma_88;
                float _fma_89;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_89) : "f"(k_regs[2]), "f"(vn_1), "f"(S[18]));
                S[18] = _fma_89;
                float _fma_90;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_90) : "f"(k_regs[3]), "f"(vn_1), "f"(S[19]));
                S[19] = _fma_90;
                float _fma_91;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_91) : "f"(k_regs[4]), "f"(vn_1), "f"(S[20]));
                S[20] = _fma_91;
                float _fma_92;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_92) : "f"(k_regs[5]), "f"(vn_1), "f"(S[21]));
                S[21] = _fma_92;
                float _fma_93;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_93) : "f"(k_regs[6]), "f"(vn_1), "f"(S[22]));
                S[22] = _fma_93;
                float _fma_94;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_94) : "f"(k_regs[7]), "f"(vn_1), "f"(S[23]));
                S[23] = _fma_94;
                float _fma_95;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_95) : "f"(k_regs[8]), "f"(vn_1), "f"(S[24]));
                S[24] = _fma_95;
                float _fma_96;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_96) : "f"(k_regs[9]), "f"(vn_1), "f"(S[25]));
                S[25] = _fma_96;
                float _fma_97;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_97) : "f"(k_regs[10]), "f"(vn_1), "f"(S[26]));
                S[26] = _fma_97;
                float _fma_98;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_98) : "f"(k_regs[11]), "f"(vn_1), "f"(S[27]));
                S[27] = _fma_98;
                float _fma_99;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_99) : "f"(k_regs[12]), "f"(vn_1), "f"(S[28]));
                S[28] = _fma_99;
                float _fma_100;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_100) : "f"(k_regs[13]), "f"(vn_1), "f"(S[29]));
                S[29] = _fma_100;
                float _fma_101;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_101) : "f"(k_regs[14]), "f"(vn_1), "f"(S[30]));
                S[30] = _fma_101;
                float _fma_102;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_102) : "f"(k_regs[15]), "f"(vn_1), "f"(S[31]));
                S[31] = _fma_102;
                int m_1 = t * 3 + 1;
                unsigned int kbase_1 = sK_addr + (unsigned int)(m_1 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(kbase_1));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(kbase_1 + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(kbase_1 + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(kbase_1 + 384));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1]))
                    : "r"(sV_addr + (unsigned int)(m_1 * 256) + group_byte));
                float beta_1 = sBeta[m_1];
                float acc0_x_1 = 0.0f;
                float acc0_y_1 = 0.0f;
                float acc1_x_1 = 0.0f;
                float acc1_y_1 = 0.0f;
                float _fma_103;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_103) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x_1));
                acc0_x_1 = _fma_103;
                float _fma_104;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_104) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y_1));
                acc0_y_1 = _fma_104;
                float _fma_105;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_105) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x_1));
                acc1_x_1 = _fma_105;
                float _fma_106;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_106) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y_1));
                acc1_y_1 = _fma_106;
                float _fma_107;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_107) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x_1));
                acc0_x_1 = _fma_107;
                float _fma_108;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_108) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y_1));
                acc0_y_1 = _fma_108;
                float _fma_109;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_109) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x_1));
                acc1_x_1 = _fma_109;
                float _fma_110;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_110) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y_1));
                acc1_y_1 = _fma_110;
                float _fma_111;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_111) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x_1));
                acc0_x_1 = _fma_111;
                float _fma_112;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_112) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y_1));
                acc0_y_1 = _fma_112;
                float _fma_113;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_113) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x_1));
                acc1_x_1 = _fma_113;
                float _fma_114;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_114) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y_1));
                acc1_y_1 = _fma_114;
                float _fma_115;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_115) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x_1));
                acc0_x_1 = _fma_115;
                float _fma_116;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_116) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y_1));
                acc0_y_1 = _fma_116;
                float _fma_117;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_117) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x_1));
                acc1_x_1 = _fma_117;
                float _fma_118;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_118) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y_1));
                acc1_y_1 = _fma_118;
                float _add_119;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_119) : "f"(acc0_x_1), "f"(acc1_x_1));
                float _add_120;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_120) : "f"(acc0_y_1), "f"(acc1_y_1));
                float dot_1 = _add_119 + _add_120;
                float _shfl_xor_sync_121 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 1);
                dot_1 = dot_1 + _shfl_xor_sync_121;
                float _shfl_xor_sync_122 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 2);
                dot_1 = dot_1 + _shfl_xor_sync_122;
                float _shfl_xor_sync_123 = __shfl_xor_sync(0xFFFFFFFF, dot_1, 4);
                dot_1 = dot_1 + _shfl_xor_sync_123;
                float vn_2 = (v_regs[0] - dot_1) * beta_1;
                float _fma_124;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_124) : "f"(k_regs[0]), "f"(vn_2), "f"(S[0]));
                S[0] = _fma_124;
                float _fma_125;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_125) : "f"(k_regs[1]), "f"(vn_2), "f"(S[1]));
                S[1] = _fma_125;
                float _fma_126;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_126) : "f"(k_regs[2]), "f"(vn_2), "f"(S[2]));
                S[2] = _fma_126;
                float _fma_127;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_127) : "f"(k_regs[3]), "f"(vn_2), "f"(S[3]));
                S[3] = _fma_127;
                float _fma_128;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_128) : "f"(k_regs[4]), "f"(vn_2), "f"(S[4]));
                S[4] = _fma_128;
                float _fma_129;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_129) : "f"(k_regs[5]), "f"(vn_2), "f"(S[5]));
                S[5] = _fma_129;
                float _fma_130;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_130) : "f"(k_regs[6]), "f"(vn_2), "f"(S[6]));
                S[6] = _fma_130;
                float _fma_131;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_131) : "f"(k_regs[7]), "f"(vn_2), "f"(S[7]));
                S[7] = _fma_131;
                float _fma_132;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_132) : "f"(k_regs[8]), "f"(vn_2), "f"(S[8]));
                S[8] = _fma_132;
                float _fma_133;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_133) : "f"(k_regs[9]), "f"(vn_2), "f"(S[9]));
                S[9] = _fma_133;
                float _fma_134;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_134) : "f"(k_regs[10]), "f"(vn_2), "f"(S[10]));
                S[10] = _fma_134;
                float _fma_135;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_135) : "f"(k_regs[11]), "f"(vn_2), "f"(S[11]));
                S[11] = _fma_135;
                float _fma_136;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_136) : "f"(k_regs[12]), "f"(vn_2), "f"(S[12]));
                S[12] = _fma_136;
                float _fma_137;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_137) : "f"(k_regs[13]), "f"(vn_2), "f"(S[13]));
                S[13] = _fma_137;
                float _fma_138;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_138) : "f"(k_regs[14]), "f"(vn_2), "f"(S[14]));
                S[14] = _fma_138;
                float _fma_139;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_139) : "f"(k_regs[15]), "f"(vn_2), "f"(S[15]));
                S[15] = _fma_139;
                float acc0_x_2 = 0.0f;
                float acc0_y_2 = 0.0f;
                float acc1_x_2 = 0.0f;
                float acc1_y_2 = 0.0f;
                float _fma_140;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_140) : "f"(S[16]), "f"(k_regs[0]), "f"(acc0_x_2));
                acc0_x_2 = _fma_140;
                float _fma_141;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_141) : "f"(S[17]), "f"(k_regs[1]), "f"(acc0_y_2));
                acc0_y_2 = _fma_141;
                float _fma_142;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_142) : "f"(S[18]), "f"(k_regs[2]), "f"(acc1_x_2));
                acc1_x_2 = _fma_142;
                float _fma_143;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_143) : "f"(S[19]), "f"(k_regs[3]), "f"(acc1_y_2));
                acc1_y_2 = _fma_143;
                float _fma_144;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_144) : "f"(S[20]), "f"(k_regs[4]), "f"(acc0_x_2));
                acc0_x_2 = _fma_144;
                float _fma_145;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_145) : "f"(S[21]), "f"(k_regs[5]), "f"(acc0_y_2));
                acc0_y_2 = _fma_145;
                float _fma_146;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_146) : "f"(S[22]), "f"(k_regs[6]), "f"(acc1_x_2));
                acc1_x_2 = _fma_146;
                float _fma_147;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_147) : "f"(S[23]), "f"(k_regs[7]), "f"(acc1_y_2));
                acc1_y_2 = _fma_147;
                float _fma_148;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_148) : "f"(S[24]), "f"(k_regs[8]), "f"(acc0_x_2));
                acc0_x_2 = _fma_148;
                float _fma_149;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_149) : "f"(S[25]), "f"(k_regs[9]), "f"(acc0_y_2));
                acc0_y_2 = _fma_149;
                float _fma_150;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_150) : "f"(S[26]), "f"(k_regs[10]), "f"(acc1_x_2));
                acc1_x_2 = _fma_150;
                float _fma_151;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_151) : "f"(S[27]), "f"(k_regs[11]), "f"(acc1_y_2));
                acc1_y_2 = _fma_151;
                float _fma_152;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_152) : "f"(S[28]), "f"(k_regs[12]), "f"(acc0_x_2));
                acc0_x_2 = _fma_152;
                float _fma_153;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_153) : "f"(S[29]), "f"(k_regs[13]), "f"(acc0_y_2));
                acc0_y_2 = _fma_153;
                float _fma_154;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_154) : "f"(S[30]), "f"(k_regs[14]), "f"(acc1_x_2));
                acc1_x_2 = _fma_154;
                float _fma_155;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_155) : "f"(S[31]), "f"(k_regs[15]), "f"(acc1_y_2));
                acc1_y_2 = _fma_155;
                float _add_156;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_156) : "f"(acc0_x_2), "f"(acc1_x_2));
                float _add_157;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_157) : "f"(acc0_y_2), "f"(acc1_y_2));
                float dot_2 = _add_156 + _add_157;
                float _shfl_xor_sync_158 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 1);
                dot_2 = dot_2 + _shfl_xor_sync_158;
                float _shfl_xor_sync_159 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 2);
                dot_2 = dot_2 + _shfl_xor_sync_159;
                float _shfl_xor_sync_160 = __shfl_xor_sync(0xFFFFFFFF, dot_2, 4);
                dot_2 = dot_2 + _shfl_xor_sync_160;
                float vn_3 = (v_regs[1] - dot_2) * beta_1;
                float _fma_161;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_161) : "f"(k_regs[0]), "f"(vn_3), "f"(S[16]));
                S[16] = _fma_161;
                float _fma_162;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_162) : "f"(k_regs[1]), "f"(vn_3), "f"(S[17]));
                S[17] = _fma_162;
                float _fma_163;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_163) : "f"(k_regs[2]), "f"(vn_3), "f"(S[18]));
                S[18] = _fma_163;
                float _fma_164;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_164) : "f"(k_regs[3]), "f"(vn_3), "f"(S[19]));
                S[19] = _fma_164;
                float _fma_165;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_165) : "f"(k_regs[4]), "f"(vn_3), "f"(S[20]));
                S[20] = _fma_165;
                float _fma_166;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_166) : "f"(k_regs[5]), "f"(vn_3), "f"(S[21]));
                S[21] = _fma_166;
                float _fma_167;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_167) : "f"(k_regs[6]), "f"(vn_3), "f"(S[22]));
                S[22] = _fma_167;
                float _fma_168;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_168) : "f"(k_regs[7]), "f"(vn_3), "f"(S[23]));
                S[23] = _fma_168;
                float _fma_169;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_169) : "f"(k_regs[8]), "f"(vn_3), "f"(S[24]));
                S[24] = _fma_169;
                float _fma_170;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_170) : "f"(k_regs[9]), "f"(vn_3), "f"(S[25]));
                S[25] = _fma_170;
                float _fma_171;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_171) : "f"(k_regs[10]), "f"(vn_3), "f"(S[26]));
                S[26] = _fma_171;
                float _fma_172;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_172) : "f"(k_regs[11]), "f"(vn_3), "f"(S[27]));
                S[27] = _fma_172;
                float _fma_173;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_173) : "f"(k_regs[12]), "f"(vn_3), "f"(S[28]));
                S[28] = _fma_173;
                float _fma_174;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_174) : "f"(k_regs[13]), "f"(vn_3), "f"(S[29]));
                S[29] = _fma_174;
                float _fma_175;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_175) : "f"(k_regs[14]), "f"(vn_3), "f"(S[30]));
                S[30] = _fma_175;
                float _fma_176;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_176) : "f"(k_regs[15]), "f"(vn_3), "f"(S[31]));
                S[31] = _fma_176;
                int m_2 = t * 3 + 2;
                unsigned int kbase_2 = sK_addr + (unsigned int)(m_2 * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(kbase_2));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(kbase_2 + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(kbase_2 + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(kbase_2 + 384));
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&v_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_regs[(0) + 1]))
                    : "r"(sV_addr + (unsigned int)(m_2 * 256) + group_byte));
                float beta_2 = sBeta[m_2];
                float acc0_x_3 = 0.0f;
                float acc0_y_3 = 0.0f;
                float acc1_x_3 = 0.0f;
                float acc1_y_3 = 0.0f;
                float _fma_177;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_177) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x_3));
                acc0_x_3 = _fma_177;
                float _fma_178;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_178) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y_3));
                acc0_y_3 = _fma_178;
                float _fma_179;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_179) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x_3));
                acc1_x_3 = _fma_179;
                float _fma_180;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_180) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y_3));
                acc1_y_3 = _fma_180;
                float _fma_181;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_181) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x_3));
                acc0_x_3 = _fma_181;
                float _fma_182;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_182) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y_3));
                acc0_y_3 = _fma_182;
                float _fma_183;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_183) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x_3));
                acc1_x_3 = _fma_183;
                float _fma_184;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_184) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y_3));
                acc1_y_3 = _fma_184;
                float _fma_185;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_185) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x_3));
                acc0_x_3 = _fma_185;
                float _fma_186;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_186) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y_3));
                acc0_y_3 = _fma_186;
                float _fma_187;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_187) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x_3));
                acc1_x_3 = _fma_187;
                float _fma_188;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_188) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y_3));
                acc1_y_3 = _fma_188;
                float _fma_189;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_189) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x_3));
                acc0_x_3 = _fma_189;
                float _fma_190;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_190) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y_3));
                acc0_y_3 = _fma_190;
                float _fma_191;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_191) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x_3));
                acc1_x_3 = _fma_191;
                float _fma_192;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_192) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y_3));
                acc1_y_3 = _fma_192;
                float _add_193;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_193) : "f"(acc0_x_3), "f"(acc1_x_3));
                float _add_194;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_194) : "f"(acc0_y_3), "f"(acc1_y_3));
                float dot_3 = _add_193 + _add_194;
                float _shfl_xor_sync_195 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 1);
                dot_3 = dot_3 + _shfl_xor_sync_195;
                float _shfl_xor_sync_196 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 2);
                dot_3 = dot_3 + _shfl_xor_sync_196;
                float _shfl_xor_sync_197 = __shfl_xor_sync(0xFFFFFFFF, dot_3, 4);
                dot_3 = dot_3 + _shfl_xor_sync_197;
                float vn_4 = (v_regs[0] - dot_3) * beta_2;
                float _fma_198;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_198) : "f"(k_regs[0]), "f"(vn_4), "f"(S[0]));
                S[0] = _fma_198;
                float _fma_199;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_199) : "f"(k_regs[1]), "f"(vn_4), "f"(S[1]));
                S[1] = _fma_199;
                float _fma_200;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_200) : "f"(k_regs[2]), "f"(vn_4), "f"(S[2]));
                S[2] = _fma_200;
                float _fma_201;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_201) : "f"(k_regs[3]), "f"(vn_4), "f"(S[3]));
                S[3] = _fma_201;
                float _fma_202;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_202) : "f"(k_regs[4]), "f"(vn_4), "f"(S[4]));
                S[4] = _fma_202;
                float _fma_203;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_203) : "f"(k_regs[5]), "f"(vn_4), "f"(S[5]));
                S[5] = _fma_203;
                float _fma_204;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_204) : "f"(k_regs[6]), "f"(vn_4), "f"(S[6]));
                S[6] = _fma_204;
                float _fma_205;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_205) : "f"(k_regs[7]), "f"(vn_4), "f"(S[7]));
                S[7] = _fma_205;
                float _fma_206;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_206) : "f"(k_regs[8]), "f"(vn_4), "f"(S[8]));
                S[8] = _fma_206;
                float _fma_207;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_207) : "f"(k_regs[9]), "f"(vn_4), "f"(S[9]));
                S[9] = _fma_207;
                float _fma_208;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_208) : "f"(k_regs[10]), "f"(vn_4), "f"(S[10]));
                S[10] = _fma_208;
                float _fma_209;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_209) : "f"(k_regs[11]), "f"(vn_4), "f"(S[11]));
                S[11] = _fma_209;
                float _fma_210;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_210) : "f"(k_regs[12]), "f"(vn_4), "f"(S[12]));
                S[12] = _fma_210;
                float _fma_211;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_211) : "f"(k_regs[13]), "f"(vn_4), "f"(S[13]));
                S[13] = _fma_211;
                float _fma_212;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_212) : "f"(k_regs[14]), "f"(vn_4), "f"(S[14]));
                S[14] = _fma_212;
                float _fma_213;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_213) : "f"(k_regs[15]), "f"(vn_4), "f"(S[15]));
                S[15] = _fma_213;
                float acc0_x_4 = 0.0f;
                float acc0_y_4 = 0.0f;
                float acc1_x_4 = 0.0f;
                float acc1_y_4 = 0.0f;
                float _fma_214;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_214) : "f"(S[16]), "f"(k_regs[0]), "f"(acc0_x_4));
                acc0_x_4 = _fma_214;
                float _fma_215;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_215) : "f"(S[17]), "f"(k_regs[1]), "f"(acc0_y_4));
                acc0_y_4 = _fma_215;
                float _fma_216;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_216) : "f"(S[18]), "f"(k_regs[2]), "f"(acc1_x_4));
                acc1_x_4 = _fma_216;
                float _fma_217;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_217) : "f"(S[19]), "f"(k_regs[3]), "f"(acc1_y_4));
                acc1_y_4 = _fma_217;
                float _fma_218;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_218) : "f"(S[20]), "f"(k_regs[4]), "f"(acc0_x_4));
                acc0_x_4 = _fma_218;
                float _fma_219;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_219) : "f"(S[21]), "f"(k_regs[5]), "f"(acc0_y_4));
                acc0_y_4 = _fma_219;
                float _fma_220;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_220) : "f"(S[22]), "f"(k_regs[6]), "f"(acc1_x_4));
                acc1_x_4 = _fma_220;
                float _fma_221;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_221) : "f"(S[23]), "f"(k_regs[7]), "f"(acc1_y_4));
                acc1_y_4 = _fma_221;
                float _fma_222;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_222) : "f"(S[24]), "f"(k_regs[8]), "f"(acc0_x_4));
                acc0_x_4 = _fma_222;
                float _fma_223;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_223) : "f"(S[25]), "f"(k_regs[9]), "f"(acc0_y_4));
                acc0_y_4 = _fma_223;
                float _fma_224;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_224) : "f"(S[26]), "f"(k_regs[10]), "f"(acc1_x_4));
                acc1_x_4 = _fma_224;
                float _fma_225;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_225) : "f"(S[27]), "f"(k_regs[11]), "f"(acc1_y_4));
                acc1_y_4 = _fma_225;
                float _fma_226;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_226) : "f"(S[28]), "f"(k_regs[12]), "f"(acc0_x_4));
                acc0_x_4 = _fma_226;
                float _fma_227;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_227) : "f"(S[29]), "f"(k_regs[13]), "f"(acc0_y_4));
                acc0_y_4 = _fma_227;
                float _fma_228;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_228) : "f"(S[30]), "f"(k_regs[14]), "f"(acc1_x_4));
                acc1_x_4 = _fma_228;
                float _fma_229;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_229) : "f"(S[31]), "f"(k_regs[15]), "f"(acc1_y_4));
                acc1_y_4 = _fma_229;
                float _add_230;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_230) : "f"(acc0_x_4), "f"(acc1_x_4));
                float _add_231;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_231) : "f"(acc0_y_4), "f"(acc1_y_4));
                float dot_4 = _add_230 + _add_231;
                float _shfl_xor_sync_232 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 1);
                dot_4 = dot_4 + _shfl_xor_sync_232;
                float _shfl_xor_sync_233 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 2);
                dot_4 = dot_4 + _shfl_xor_sync_233;
                float _shfl_xor_sync_234 = __shfl_xor_sync(0xFFFFFFFF, dot_4, 4);
                dot_4 = dot_4 + _shfl_xor_sync_234;
                float vn_5 = (v_regs[1] - dot_4) * beta_2;
                float _fma_235;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_235) : "f"(k_regs[0]), "f"(vn_5), "f"(S[16]));
                S[16] = _fma_235;
                float _fma_236;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_236) : "f"(k_regs[1]), "f"(vn_5), "f"(S[17]));
                S[17] = _fma_236;
                float _fma_237;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_237) : "f"(k_regs[2]), "f"(vn_5), "f"(S[18]));
                S[18] = _fma_237;
                float _fma_238;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_238) : "f"(k_regs[3]), "f"(vn_5), "f"(S[19]));
                S[19] = _fma_238;
                float _fma_239;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_239) : "f"(k_regs[4]), "f"(vn_5), "f"(S[20]));
                S[20] = _fma_239;
                float _fma_240;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_240) : "f"(k_regs[5]), "f"(vn_5), "f"(S[21]));
                S[21] = _fma_240;
                float _fma_241;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_241) : "f"(k_regs[6]), "f"(vn_5), "f"(S[22]));
                S[22] = _fma_241;
                float _fma_242;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_242) : "f"(k_regs[7]), "f"(vn_5), "f"(S[23]));
                S[23] = _fma_242;
                float _fma_243;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_243) : "f"(k_regs[8]), "f"(vn_5), "f"(S[24]));
                S[24] = _fma_243;
                float _fma_244;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_244) : "f"(k_regs[9]), "f"(vn_5), "f"(S[25]));
                S[25] = _fma_244;
                float _fma_245;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_245) : "f"(k_regs[10]), "f"(vn_5), "f"(S[26]));
                S[26] = _fma_245;
                float _fma_246;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_246) : "f"(k_regs[11]), "f"(vn_5), "f"(S[27]));
                S[27] = _fma_246;
                float _fma_247;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_247) : "f"(k_regs[12]), "f"(vn_5), "f"(S[28]));
                S[28] = _fma_247;
                float _fma_248;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_248) : "f"(k_regs[13]), "f"(vn_5), "f"(S[29]));
                S[29] = _fma_248;
                float _fma_249;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_249) : "f"(k_regs[14]), "f"(vn_5), "f"(S[30]));
                S[30] = _fma_249;
                float _fma_250;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_250) : "f"(k_regs[15]), "f"(vn_5), "f"(S[31]));
                S[31] = _fma_250;
                unsigned int qbase = sQ_addr + (unsigned int)(t * 512) + lane_byte;
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(0) + 3]))
                    : "r"(qbase));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(4) + 3]))
                    : "r"(qbase + 128));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(8) + 3]))
                    : "r"(qbase + 256));
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&k_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_regs[(12) + 3]))
                    : "r"(qbase + 384));
                float acc0_x_5 = 0.0f;
                float acc0_y_5 = 0.0f;
                float acc1_x_5 = 0.0f;
                float acc1_y_5 = 0.0f;
                float _fma_251;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_251) : "f"(S[0]), "f"(k_regs[0]), "f"(acc0_x_5));
                acc0_x_5 = _fma_251;
                float _fma_252;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_252) : "f"(S[1]), "f"(k_regs[1]), "f"(acc0_y_5));
                acc0_y_5 = _fma_252;
                float _fma_253;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_253) : "f"(S[2]), "f"(k_regs[2]), "f"(acc1_x_5));
                acc1_x_5 = _fma_253;
                float _fma_254;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_254) : "f"(S[3]), "f"(k_regs[3]), "f"(acc1_y_5));
                acc1_y_5 = _fma_254;
                float _fma_255;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_255) : "f"(S[4]), "f"(k_regs[4]), "f"(acc0_x_5));
                acc0_x_5 = _fma_255;
                float _fma_256;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_256) : "f"(S[5]), "f"(k_regs[5]), "f"(acc0_y_5));
                acc0_y_5 = _fma_256;
                float _fma_257;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_257) : "f"(S[6]), "f"(k_regs[6]), "f"(acc1_x_5));
                acc1_x_5 = _fma_257;
                float _fma_258;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_258) : "f"(S[7]), "f"(k_regs[7]), "f"(acc1_y_5));
                acc1_y_5 = _fma_258;
                float _fma_259;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_259) : "f"(S[8]), "f"(k_regs[8]), "f"(acc0_x_5));
                acc0_x_5 = _fma_259;
                float _fma_260;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_260) : "f"(S[9]), "f"(k_regs[9]), "f"(acc0_y_5));
                acc0_y_5 = _fma_260;
                float _fma_261;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_261) : "f"(S[10]), "f"(k_regs[10]), "f"(acc1_x_5));
                acc1_x_5 = _fma_261;
                float _fma_262;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_262) : "f"(S[11]), "f"(k_regs[11]), "f"(acc1_y_5));
                acc1_y_5 = _fma_262;
                float _fma_263;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_263) : "f"(S[12]), "f"(k_regs[12]), "f"(acc0_x_5));
                acc0_x_5 = _fma_263;
                float _fma_264;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_264) : "f"(S[13]), "f"(k_regs[13]), "f"(acc0_y_5));
                acc0_y_5 = _fma_264;
                float _fma_265;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_265) : "f"(S[14]), "f"(k_regs[14]), "f"(acc1_x_5));
                acc1_x_5 = _fma_265;
                float _fma_266;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_266) : "f"(S[15]), "f"(k_regs[15]), "f"(acc1_y_5));
                acc1_y_5 = _fma_266;
                float _add_267;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_267) : "f"(acc0_x_5), "f"(acc1_x_5));
                float _add_268;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_268) : "f"(acc0_y_5), "f"(acc1_y_5));
                float dot_5 = _add_267 + _add_268;
                float _shfl_xor_sync_269 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 1);
                dot_5 = dot_5 + _shfl_xor_sync_269;
                float _shfl_xor_sync_270 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 2);
                dot_5 = dot_5 + _shfl_xor_sync_270;
                float _shfl_xor_sync_271 = __shfl_xor_sync(0xFFFFFFFF, dot_5, 4);
                dot_5 = dot_5 + _shfl_xor_sync_271;
                o4[0] = dot_5;
                float acc0_x_6 = 0.0f;
                float acc0_y_6 = 0.0f;
                float acc1_x_6 = 0.0f;
                float acc1_y_6 = 0.0f;
                float _fma_272;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_272) : "f"(S[16]), "f"(k_regs[0]), "f"(acc0_x_6));
                acc0_x_6 = _fma_272;
                float _fma_273;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_273) : "f"(S[17]), "f"(k_regs[1]), "f"(acc0_y_6));
                acc0_y_6 = _fma_273;
                float _fma_274;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_274) : "f"(S[18]), "f"(k_regs[2]), "f"(acc1_x_6));
                acc1_x_6 = _fma_274;
                float _fma_275;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_275) : "f"(S[19]), "f"(k_regs[3]), "f"(acc1_y_6));
                acc1_y_6 = _fma_275;
                float _fma_276;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_276) : "f"(S[20]), "f"(k_regs[4]), "f"(acc0_x_6));
                acc0_x_6 = _fma_276;
                float _fma_277;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_277) : "f"(S[21]), "f"(k_regs[5]), "f"(acc0_y_6));
                acc0_y_6 = _fma_277;
                float _fma_278;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_278) : "f"(S[22]), "f"(k_regs[6]), "f"(acc1_x_6));
                acc1_x_6 = _fma_278;
                float _fma_279;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_279) : "f"(S[23]), "f"(k_regs[7]), "f"(acc1_y_6));
                acc1_y_6 = _fma_279;
                float _fma_280;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_280) : "f"(S[24]), "f"(k_regs[8]), "f"(acc0_x_6));
                acc0_x_6 = _fma_280;
                float _fma_281;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_281) : "f"(S[25]), "f"(k_regs[9]), "f"(acc0_y_6));
                acc0_y_6 = _fma_281;
                float _fma_282;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_282) : "f"(S[26]), "f"(k_regs[10]), "f"(acc1_x_6));
                acc1_x_6 = _fma_282;
                float _fma_283;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_283) : "f"(S[27]), "f"(k_regs[11]), "f"(acc1_y_6));
                acc1_y_6 = _fma_283;
                float _fma_284;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_284) : "f"(S[28]), "f"(k_regs[12]), "f"(acc0_x_6));
                acc0_x_6 = _fma_284;
                float _fma_285;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_285) : "f"(S[29]), "f"(k_regs[13]), "f"(acc0_y_6));
                acc0_y_6 = _fma_285;
                float _fma_286;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_286) : "f"(S[30]), "f"(k_regs[14]), "f"(acc1_x_6));
                acc1_x_6 = _fma_286;
                float _fma_287;
                asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_287) : "f"(S[31]), "f"(k_regs[15]), "f"(acc1_y_6));
                acc1_y_6 = _fma_287;
                float _add_288;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_288) : "f"(acc0_x_6), "f"(acc1_x_6));
                float _add_289;
                asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_289) : "f"(acc0_y_6), "f"(acc1_y_6));
                float dot_6 = _add_288 + _add_289;
                float _shfl_xor_sync_290 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 1);
                dot_6 = dot_6 + _shfl_xor_sync_290;
                float _shfl_xor_sync_291 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 2);
                dot_6 = dot_6 + _shfl_xor_sync_291;
                float _shfl_xor_sync_292 = __shfl_xor_sync(0xFFFFFFFF, dot_6, 4);
                dot_6 = dot_6 + _shfl_xor_sync_292;
                o4[1] = dot_6;
                if (u == 0) {
                    long long out_index = (long long)n * out_stride_p0 + (long long)t * out_stride_p1 + (long long)h * out_stride_p2;
                    alignas(8) unsigned int packed[1];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o4[_lp*2 + 0], o4[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    reinterpret_cast<unsigned*>(out + (out_index + (long long)row0))[0] = reinterpret_cast<unsigned*>(packed)[0];
                }
            }
            if (write_state_slot_valid != 0) {
                if (disable_state_update == 0) {
                    uint32_t _read_special_reg_293;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(_read_special_reg_293));
                    int tid_r = (int)_read_special_reg_293;
                    long long noise_at = read_slot_head + (long long)(tid_r / 8 * 2) * state_stride_p2 + (long long)((tid_r - tid_r / 8 * 8) * 4);
                    uint32_t ro_nan_bits;
                    asm("{ .reg .pred p; setp.nan.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(ro_nan_bits) : "f"(o4[0]), "f"(o4[1]));
                    bool ro_nan = ro_nan_bits != 0;
                    if (philox_rounds != 0) {
                        bool nan = ro_nan;
                        long long last = noise_at + state_stride_p2 + 32ll;
                        nan = nan || state_stride_p2 < 0ll || (unsigned int)(last >> 32ll) != (unsigned int)(noise_at >> 32ll);
                        int _warp_vote_294 = __any_sync(__activemask(), nan);
                        if (__builtin_expect(_warp_vote_294 == 0, 1)) {
                            if (philox_rounds == 10) {
                                unsigned int lo_base = (unsigned int)noise_at;
                                unsigned int stride_lo = (unsigned int)state_stride_p2;
                                unsigned long long w0q = (unsigned long long)((unsigned int)(noise_at >> 32ll) ^ seed_lo) * 3528531795ull;
                                unsigned long long p0_row = (unsigned long long)lo_base * 3528531795ull;
                                unsigned long long p0_stride = (unsigned long long)stride_lo * 3528531795ull;
                                unsigned int key0 = seed_lo + 2654435769u;
                                unsigned int key1 = seed_hi;
                                unsigned long long p0_0 = p0_row;
                                h_noise[2] = (unsigned int)(p0_0 >> 32ull) ^ key1;
                                h_noise[3] = (unsigned int)p0_0;
                                unsigned long long p0_1 = p0_row;
                                p0_1 = p0_1 + 32ull * 3528531795ull;
                                h_noise[6] = (unsigned int)(p0_1 >> 32ull) ^ key1;
                                h_noise[7] = (unsigned int)p0_1;
                                unsigned long long p0_2 = p0_row;
                                p0_2 = p0_2 + p0_stride;
                                h_noise[10] = (unsigned int)(p0_2 >> 32ull) ^ key1;
                                h_noise[11] = (unsigned int)p0_2;
                                unsigned long long p0_3 = p0_row;
                                p0_3 = p0_3 + p0_stride;
                                p0_3 = p0_3 + 32ull * 3528531795ull;
                                h_noise[14] = (unsigned int)(p0_3 >> 32ull) ^ key1;
                                h_noise[15] = (unsigned int)p0_3;
                                key1 = key1 + 3144134277u;
                                unsigned long long q1_0 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(q1_0 >> 32ull) ^ key0;
                                h_noise[1] = (unsigned int)q1_0;
                                h_noise[2] = (unsigned int)(w0q >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)w0q;
                                unsigned long long q1_1 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(q1_1 >> 32ull) ^ key0;
                                h_noise[5] = (unsigned int)q1_1;
                                h_noise[6] = (unsigned int)(w0q >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)w0q;
                                unsigned long long q1_2 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(q1_2 >> 32ull) ^ key0;
                                h_noise[9] = (unsigned int)q1_2;
                                h_noise[10] = (unsigned int)(w0q >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)w0q;
                                unsigned long long q1_3 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(q1_3 >> 32ull) ^ key0;
                                h_noise[13] = (unsigned int)q1_3;
                                h_noise[14] = (unsigned int)(w0q >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)w0q;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_0 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_0 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_0 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_0;
                                h_noise[2] = (unsigned int)(u0_0 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_0;
                                unsigned long long u0_1 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_1 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_1 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_1;
                                h_noise[6] = (unsigned int)(u0_1 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_1;
                                unsigned long long u0_2 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_2 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_2 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_2;
                                h_noise[10] = (unsigned int)(u0_2 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_2;
                                unsigned long long u0_3 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_3 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_3 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_3;
                                h_noise[14] = (unsigned int)(u0_3 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_3;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_4 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_4 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_4 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_4;
                                h_noise[2] = (unsigned int)(u0_4 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_4;
                                unsigned long long u0_5 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_5 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_5 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_5;
                                h_noise[6] = (unsigned int)(u0_5 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_5;
                                unsigned long long u0_6 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_6 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_6 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_6;
                                h_noise[10] = (unsigned int)(u0_6 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_6;
                                unsigned long long u0_7 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_7 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_7 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_7;
                                h_noise[14] = (unsigned int)(u0_7 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_7;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_8 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_8 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_8 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_8;
                                h_noise[2] = (unsigned int)(u0_8 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_8;
                                unsigned long long u0_9 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_9 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_9 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_9;
                                h_noise[6] = (unsigned int)(u0_9 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_9;
                                unsigned long long u0_10 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_10 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_10 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_10;
                                h_noise[10] = (unsigned int)(u0_10 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_10;
                                unsigned long long u0_11 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_11 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_11 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_11;
                                h_noise[14] = (unsigned int)(u0_11 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_11;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_12 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_12 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_12 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_12;
                                h_noise[2] = (unsigned int)(u0_12 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_12;
                                unsigned long long u0_13 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_13 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_13 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_13;
                                h_noise[6] = (unsigned int)(u0_13 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_13;
                                unsigned long long u0_14 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_14 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_14 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_14;
                                h_noise[10] = (unsigned int)(u0_14 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_14;
                                unsigned long long u0_15 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_15 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_15 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_15;
                                h_noise[14] = (unsigned int)(u0_15 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_15;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_16 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_16 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_16 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_16;
                                h_noise[2] = (unsigned int)(u0_16 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_16;
                                unsigned long long u0_17 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_17 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_17 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_17;
                                h_noise[6] = (unsigned int)(u0_17 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_17;
                                unsigned long long u0_18 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_18 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_18 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_18;
                                h_noise[10] = (unsigned int)(u0_18 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_18;
                                unsigned long long u0_19 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_19 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_19 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_19;
                                h_noise[14] = (unsigned int)(u0_19 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_19;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_20 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_20 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_20 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_20;
                                h_noise[2] = (unsigned int)(u0_20 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_20;
                                unsigned long long u0_21 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_21 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_21 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_21;
                                h_noise[6] = (unsigned int)(u0_21 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_21;
                                unsigned long long u0_22 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_22 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_22 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_22;
                                h_noise[10] = (unsigned int)(u0_22 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_22;
                                unsigned long long u0_23 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_23 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_23 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_23;
                                h_noise[14] = (unsigned int)(u0_23 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_23;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_24 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_24 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_24 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_24;
                                h_noise[2] = (unsigned int)(u0_24 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_24;
                                unsigned long long u0_25 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_25 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_25 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_25;
                                h_noise[6] = (unsigned int)(u0_25 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_25;
                                unsigned long long u0_26 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_26 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_26 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_26;
                                h_noise[10] = (unsigned int)(u0_26 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_26;
                                unsigned long long u0_27 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_27 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_27 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_27;
                                h_noise[14] = (unsigned int)(u0_27 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_27;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned long long u0_28 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_28 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_28 >> 32ull) ^ h_noise[1] ^ key0;
                                h_noise[1] = (unsigned int)u1_28;
                                h_noise[2] = (unsigned int)(u0_28 >> 32ull) ^ h_noise[3] ^ key1;
                                h_noise[3] = (unsigned int)u0_28;
                                unsigned long long u0_29 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_29 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_29 >> 32ull) ^ h_noise[5] ^ key0;
                                h_noise[5] = (unsigned int)u1_29;
                                h_noise[6] = (unsigned int)(u0_29 >> 32ull) ^ h_noise[7] ^ key1;
                                h_noise[7] = (unsigned int)u0_29;
                                unsigned long long u0_30 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_30 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_30 >> 32ull) ^ h_noise[9] ^ key0;
                                h_noise[9] = (unsigned int)u1_30;
                                h_noise[10] = (unsigned int)(u0_30 >> 32ull) ^ h_noise[11] ^ key1;
                                h_noise[11] = (unsigned int)u0_30;
                                unsigned long long u0_31 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_31 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_31 >> 32ull) ^ h_noise[13] ^ key0;
                                h_noise[13] = (unsigned int)u1_31;
                                h_noise[14] = (unsigned int)(u0_31 >> 32ull) ^ h_noise[15] ^ key1;
                                h_noise[15] = (unsigned int)u0_31;
                                key0 = key0 + 2654435769u;
                                key1 = key1 + 3144134277u;
                                unsigned int slo = __as_u32(mul_f32_rz_noftz(S[0], __uint_as_float(125829120)));
                                unsigned int shi = __as_u32(mul_f32_rz_noftz(S[1], __uint_as_float(125829120)));
                                unsigned int tlo = slo + (h_noise[0] & 8191) & 4294959104u;
                                unsigned int thi = shi + ((h_noise[0] & 536805376) >> 16) & 4294959104u;
                                float flo;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo) : "f"(__uint_as_float(tlo)), "f"(__uint_as_float(2004877312)));
                                float fhi;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi) : "f"(__uint_as_float(thi)), "f"(__uint_as_float(2004877312)));
                                uint32_t word;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word) : "f"(fhi), "f"(flo));
                                h_words[0] = word;
                                unsigned int slo_0 = __as_u32(mul_f32_rz_noftz(S[2], __uint_as_float(125829120)));
                                unsigned int shi_0 = __as_u32(mul_f32_rz_noftz(S[3], __uint_as_float(125829120)));
                                unsigned int tlo_0 = slo_0 + (h_noise[1] & 8191) & 4294959104u;
                                unsigned int thi_0 = shi_0 + ((h_noise[1] & 536805376) >> 16) & 4294959104u;
                                float flo_0;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_0) : "f"(__uint_as_float(tlo_0)), "f"(__uint_as_float(2004877312)));
                                float fhi_0;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_0) : "f"(__uint_as_float(thi_0)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_0;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_0) : "f"(fhi_0), "f"(flo_0));
                                h_words[1] = word_0;
                                reinterpret_cast<int2*>(state + (write_rows_base))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_1 = __as_u32(mul_f32_rz_noftz(S[8], __uint_as_float(125829120)));
                                unsigned int shi_1 = __as_u32(mul_f32_rz_noftz(S[9], __uint_as_float(125829120)));
                                unsigned int tlo_1 = slo_1 + (h_noise[2] & 8191) & 4294959104u;
                                unsigned int thi_1 = shi_1 + ((h_noise[2] & 536805376) >> 16) & 4294959104u;
                                float flo_1;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_1) : "f"(__uint_as_float(tlo_1)), "f"(__uint_as_float(2004877312)));
                                float fhi_1;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_1) : "f"(__uint_as_float(thi_1)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_1;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_1) : "f"(fhi_1), "f"(flo_1));
                                h_words[0] = word_1;
                                unsigned int slo_2 = __as_u32(mul_f32_rz_noftz(S[10], __uint_as_float(125829120)));
                                unsigned int shi_2 = __as_u32(mul_f32_rz_noftz(S[11], __uint_as_float(125829120)));
                                unsigned int tlo_2 = slo_2 + (h_noise[3] & 8191) & 4294959104u;
                                unsigned int thi_2 = shi_2 + ((h_noise[3] & 536805376) >> 16) & 4294959104u;
                                float flo_2;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_2) : "f"(__uint_as_float(tlo_2)), "f"(__uint_as_float(2004877312)));
                                float fhi_2;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_2) : "f"(__uint_as_float(thi_2)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_2;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_2) : "f"(fhi_2), "f"(flo_2));
                                h_words[1] = word_2;
                                reinterpret_cast<int2*>(state + (write_rows_base + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_3 = __as_u32(mul_f32_rz_noftz(S[4], __uint_as_float(125829120)));
                                unsigned int shi_3 = __as_u32(mul_f32_rz_noftz(S[5], __uint_as_float(125829120)));
                                unsigned int tlo_3 = slo_3 + (h_noise[4] & 8191) & 4294959104u;
                                unsigned int thi_3 = shi_3 + ((h_noise[4] & 536805376) >> 16) & 4294959104u;
                                float flo_3;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_3) : "f"(__uint_as_float(tlo_3)), "f"(__uint_as_float(2004877312)));
                                float fhi_3;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_3) : "f"(__uint_as_float(thi_3)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_3;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_3) : "f"(fhi_3), "f"(flo_3));
                                h_words[0] = word_3;
                                unsigned int slo_4 = __as_u32(mul_f32_rz_noftz(S[6], __uint_as_float(125829120)));
                                unsigned int shi_4 = __as_u32(mul_f32_rz_noftz(S[7], __uint_as_float(125829120)));
                                unsigned int tlo_4 = slo_4 + (h_noise[5] & 8191) & 4294959104u;
                                unsigned int thi_4 = shi_4 + ((h_noise[5] & 536805376) >> 16) & 4294959104u;
                                float flo_4;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_4) : "f"(__uint_as_float(tlo_4)), "f"(__uint_as_float(2004877312)));
                                float fhi_4;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_4) : "f"(__uint_as_float(thi_4)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_4;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_4) : "f"(fhi_4), "f"(flo_4));
                                h_words[1] = word_4;
                                reinterpret_cast<int2*>(state + (write_rows_base + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_5 = __as_u32(mul_f32_rz_noftz(S[12], __uint_as_float(125829120)));
                                unsigned int shi_5 = __as_u32(mul_f32_rz_noftz(S[13], __uint_as_float(125829120)));
                                unsigned int tlo_5 = slo_5 + (h_noise[6] & 8191) & 4294959104u;
                                unsigned int thi_5 = shi_5 + ((h_noise[6] & 536805376) >> 16) & 4294959104u;
                                float flo_5;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_5) : "f"(__uint_as_float(tlo_5)), "f"(__uint_as_float(2004877312)));
                                float fhi_5;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_5) : "f"(__uint_as_float(thi_5)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_5;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_5) : "f"(fhi_5), "f"(flo_5));
                                h_words[0] = word_5;
                                unsigned int slo_6 = __as_u32(mul_f32_rz_noftz(S[14], __uint_as_float(125829120)));
                                unsigned int shi_6 = __as_u32(mul_f32_rz_noftz(S[15], __uint_as_float(125829120)));
                                unsigned int tlo_6 = slo_6 + (h_noise[7] & 8191) & 4294959104u;
                                unsigned int thi_6 = shi_6 + ((h_noise[7] & 536805376) >> 16) & 4294959104u;
                                float flo_6;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_6) : "f"(__uint_as_float(tlo_6)), "f"(__uint_as_float(2004877312)));
                                float fhi_6;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_6) : "f"(__uint_as_float(thi_6)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_6;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_6) : "f"(fhi_6), "f"(flo_6));
                                h_words[1] = word_6;
                                reinterpret_cast<int2*>(state + (write_rows_base + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_7 = __as_u32(mul_f32_rz_noftz(S[16], __uint_as_float(125829120)));
                                unsigned int shi_7 = __as_u32(mul_f32_rz_noftz(S[17], __uint_as_float(125829120)));
                                unsigned int tlo_7 = slo_7 + (h_noise[8] & 8191) & 4294959104u;
                                unsigned int thi_7 = shi_7 + ((h_noise[8] & 536805376) >> 16) & 4294959104u;
                                float flo_7;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_7) : "f"(__uint_as_float(tlo_7)), "f"(__uint_as_float(2004877312)));
                                float fhi_7;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_7) : "f"(__uint_as_float(thi_7)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_7;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_7) : "f"(fhi_7), "f"(flo_7));
                                h_words[0] = word_7;
                                unsigned int slo_8 = __as_u32(mul_f32_rz_noftz(S[18], __uint_as_float(125829120)));
                                unsigned int shi_8 = __as_u32(mul_f32_rz_noftz(S[19], __uint_as_float(125829120)));
                                unsigned int tlo_8 = slo_8 + (h_noise[9] & 8191) & 4294959104u;
                                unsigned int thi_8 = shi_8 + ((h_noise[9] & 536805376) >> 16) & 4294959104u;
                                float flo_8;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_8) : "f"(__uint_as_float(tlo_8)), "f"(__uint_as_float(2004877312)));
                                float fhi_8;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_8) : "f"(__uint_as_float(thi_8)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_8;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_8) : "f"(fhi_8), "f"(flo_8));
                                h_words[1] = word_8;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_9 = __as_u32(mul_f32_rz_noftz(S[24], __uint_as_float(125829120)));
                                unsigned int shi_9 = __as_u32(mul_f32_rz_noftz(S[25], __uint_as_float(125829120)));
                                unsigned int tlo_9 = slo_9 + (h_noise[10] & 8191) & 4294959104u;
                                unsigned int thi_9 = shi_9 + ((h_noise[10] & 536805376) >> 16) & 4294959104u;
                                float flo_9;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_9) : "f"(__uint_as_float(tlo_9)), "f"(__uint_as_float(2004877312)));
                                float fhi_9;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_9) : "f"(__uint_as_float(thi_9)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_9;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_9) : "f"(fhi_9), "f"(flo_9));
                                h_words[0] = word_9;
                                unsigned int slo_10 = __as_u32(mul_f32_rz_noftz(S[26], __uint_as_float(125829120)));
                                unsigned int shi_10 = __as_u32(mul_f32_rz_noftz(S[27], __uint_as_float(125829120)));
                                unsigned int tlo_10 = slo_10 + (h_noise[11] & 8191) & 4294959104u;
                                unsigned int thi_10 = shi_10 + ((h_noise[11] & 536805376) >> 16) & 4294959104u;
                                float flo_10;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_10) : "f"(__uint_as_float(tlo_10)), "f"(__uint_as_float(2004877312)));
                                float fhi_10;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_10) : "f"(__uint_as_float(thi_10)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_10;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_10) : "f"(fhi_10), "f"(flo_10));
                                h_words[1] = word_10;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_11 = __as_u32(mul_f32_rz_noftz(S[20], __uint_as_float(125829120)));
                                unsigned int shi_11 = __as_u32(mul_f32_rz_noftz(S[21], __uint_as_float(125829120)));
                                unsigned int tlo_11 = slo_11 + (h_noise[12] & 8191) & 4294959104u;
                                unsigned int thi_11 = shi_11 + ((h_noise[12] & 536805376) >> 16) & 4294959104u;
                                float flo_11;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_11) : "f"(__uint_as_float(tlo_11)), "f"(__uint_as_float(2004877312)));
                                float fhi_11;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_11) : "f"(__uint_as_float(thi_11)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_11;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_11) : "f"(fhi_11), "f"(flo_11));
                                h_words[0] = word_11;
                                unsigned int slo_12 = __as_u32(mul_f32_rz_noftz(S[22], __uint_as_float(125829120)));
                                unsigned int shi_12 = __as_u32(mul_f32_rz_noftz(S[23], __uint_as_float(125829120)));
                                unsigned int tlo_12 = slo_12 + (h_noise[13] & 8191) & 4294959104u;
                                unsigned int thi_12 = shi_12 + ((h_noise[13] & 536805376) >> 16) & 4294959104u;
                                float flo_12;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_12) : "f"(__uint_as_float(tlo_12)), "f"(__uint_as_float(2004877312)));
                                float fhi_12;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_12) : "f"(__uint_as_float(thi_12)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_12;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_12) : "f"(fhi_12), "f"(flo_12));
                                h_words[1] = word_12;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_13 = __as_u32(mul_f32_rz_noftz(S[28], __uint_as_float(125829120)));
                                unsigned int shi_13 = __as_u32(mul_f32_rz_noftz(S[29], __uint_as_float(125829120)));
                                unsigned int tlo_13 = slo_13 + (h_noise[14] & 8191) & 4294959104u;
                                unsigned int thi_13 = shi_13 + ((h_noise[14] & 536805376) >> 16) & 4294959104u;
                                float flo_13;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_13) : "f"(__uint_as_float(tlo_13)), "f"(__uint_as_float(2004877312)));
                                float fhi_13;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_13) : "f"(__uint_as_float(thi_13)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_13;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_13) : "f"(fhi_13), "f"(flo_13));
                                h_words[0] = word_13;
                                unsigned int slo_14 = __as_u32(mul_f32_rz_noftz(S[30], __uint_as_float(125829120)));
                                unsigned int shi_14 = __as_u32(mul_f32_rz_noftz(S[31], __uint_as_float(125829120)));
                                unsigned int tlo_14 = slo_14 + (h_noise[15] & 8191) & 4294959104u;
                                unsigned int thi_14 = shi_14 + ((h_noise[15] & 536805376) >> 16) & 4294959104u;
                                float flo_14;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_14) : "f"(__uint_as_float(tlo_14)), "f"(__uint_as_float(2004877312)));
                                float fhi_14;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_14) : "f"(__uint_as_float(thi_14)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_14;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_14) : "f"(fhi_14), "f"(flo_14));
                                h_words[1] = word_14;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            } else {
                                unsigned int lo_base_1 = (unsigned int)noise_at;
                                unsigned int stride_lo_1 = (unsigned int)state_stride_p2;
                                unsigned long long w0q_1 = (unsigned long long)((unsigned int)(noise_at >> 32ll) ^ seed_lo) * 3528531795ull;
                                unsigned long long p0_row_1 = (unsigned long long)lo_base_1 * 3528531795ull;
                                unsigned long long p0_stride_1 = (unsigned long long)stride_lo_1 * 3528531795ull;
                                unsigned int key0_1 = seed_lo + 2654435769u;
                                unsigned int key1_1 = seed_hi;
                                unsigned long long p0_4 = p0_row_1;
                                h_noise[2] = (unsigned int)(p0_4 >> 32ull) ^ key1_1;
                                h_noise[3] = (unsigned int)p0_4;
                                unsigned long long p0_5 = p0_row_1;
                                p0_5 = p0_5 + 32ull * 3528531795ull;
                                h_noise[6] = (unsigned int)(p0_5 >> 32ull) ^ key1_1;
                                h_noise[7] = (unsigned int)p0_5;
                                unsigned long long p0_6 = p0_row_1;
                                p0_6 = p0_6 + p0_stride_1;
                                h_noise[10] = (unsigned int)(p0_6 >> 32ull) ^ key1_1;
                                h_noise[11] = (unsigned int)p0_6;
                                unsigned long long p0_7 = p0_row_1;
                                p0_7 = p0_7 + p0_stride_1;
                                p0_7 = p0_7 + 32ull * 3528531795ull;
                                h_noise[14] = (unsigned int)(p0_7 >> 32ull) ^ key1_1;
                                h_noise[15] = (unsigned int)p0_7;
                                key1_1 = key1_1 + 3144134277u;
                                unsigned long long q1_4 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(q1_4 >> 32ull) ^ key0_1;
                                h_noise[1] = (unsigned int)q1_4;
                                h_noise[2] = (unsigned int)(w0q_1 >> 32ull) ^ h_noise[3] ^ key1_1;
                                h_noise[3] = (unsigned int)w0q_1;
                                unsigned long long q1_5 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(q1_5 >> 32ull) ^ key0_1;
                                h_noise[5] = (unsigned int)q1_5;
                                h_noise[6] = (unsigned int)(w0q_1 >> 32ull) ^ h_noise[7] ^ key1_1;
                                h_noise[7] = (unsigned int)w0q_1;
                                unsigned long long q1_6 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(q1_6 >> 32ull) ^ key0_1;
                                h_noise[9] = (unsigned int)q1_6;
                                h_noise[10] = (unsigned int)(w0q_1 >> 32ull) ^ h_noise[11] ^ key1_1;
                                h_noise[11] = (unsigned int)w0q_1;
                                unsigned long long q1_7 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(q1_7 >> 32ull) ^ key0_1;
                                h_noise[13] = (unsigned int)q1_7;
                                h_noise[14] = (unsigned int)(w0q_1 >> 32ull) ^ h_noise[15] ^ key1_1;
                                h_noise[15] = (unsigned int)w0q_1;
                                key0_1 = key0_1 + 2654435769u;
                                key1_1 = key1_1 + 3144134277u;
                                unsigned long long u0_32 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_32 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_32 >> 32ull) ^ h_noise[1] ^ key0_1;
                                h_noise[1] = (unsigned int)u1_32;
                                h_noise[2] = (unsigned int)(u0_32 >> 32ull) ^ h_noise[3] ^ key1_1;
                                h_noise[3] = (unsigned int)u0_32;
                                unsigned long long u0_33 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_33 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_33 >> 32ull) ^ h_noise[5] ^ key0_1;
                                h_noise[5] = (unsigned int)u1_33;
                                h_noise[6] = (unsigned int)(u0_33 >> 32ull) ^ h_noise[7] ^ key1_1;
                                h_noise[7] = (unsigned int)u0_33;
                                unsigned long long u0_34 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_34 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_34 >> 32ull) ^ h_noise[9] ^ key0_1;
                                h_noise[9] = (unsigned int)u1_34;
                                h_noise[10] = (unsigned int)(u0_34 >> 32ull) ^ h_noise[11] ^ key1_1;
                                h_noise[11] = (unsigned int)u0_34;
                                unsigned long long u0_35 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_35 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_35 >> 32ull) ^ h_noise[13] ^ key0_1;
                                h_noise[13] = (unsigned int)u1_35;
                                h_noise[14] = (unsigned int)(u0_35 >> 32ull) ^ h_noise[15] ^ key1_1;
                                h_noise[15] = (unsigned int)u0_35;
                                key0_1 = key0_1 + 2654435769u;
                                key1_1 = key1_1 + 3144134277u;
                                unsigned long long u0_36 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_36 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_36 >> 32ull) ^ h_noise[1] ^ key0_1;
                                h_noise[1] = (unsigned int)u1_36;
                                h_noise[2] = (unsigned int)(u0_36 >> 32ull) ^ h_noise[3] ^ key1_1;
                                h_noise[3] = (unsigned int)u0_36;
                                unsigned long long u0_37 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_37 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_37 >> 32ull) ^ h_noise[5] ^ key0_1;
                                h_noise[5] = (unsigned int)u1_37;
                                h_noise[6] = (unsigned int)(u0_37 >> 32ull) ^ h_noise[7] ^ key1_1;
                                h_noise[7] = (unsigned int)u0_37;
                                unsigned long long u0_38 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_38 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_38 >> 32ull) ^ h_noise[9] ^ key0_1;
                                h_noise[9] = (unsigned int)u1_38;
                                h_noise[10] = (unsigned int)(u0_38 >> 32ull) ^ h_noise[11] ^ key1_1;
                                h_noise[11] = (unsigned int)u0_38;
                                unsigned long long u0_39 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_39 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_39 >> 32ull) ^ h_noise[13] ^ key0_1;
                                h_noise[13] = (unsigned int)u1_39;
                                h_noise[14] = (unsigned int)(u0_39 >> 32ull) ^ h_noise[15] ^ key1_1;
                                h_noise[15] = (unsigned int)u0_39;
                                key0_1 = key0_1 + 2654435769u;
                                key1_1 = key1_1 + 3144134277u;
                                unsigned long long u0_40 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long u1_40 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(u1_40 >> 32ull) ^ h_noise[1] ^ key0_1;
                                h_noise[1] = (unsigned int)u1_40;
                                h_noise[2] = (unsigned int)(u0_40 >> 32ull) ^ h_noise[3] ^ key1_1;
                                h_noise[3] = (unsigned int)u0_40;
                                unsigned long long u0_41 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long u1_41 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(u1_41 >> 32ull) ^ h_noise[5] ^ key0_1;
                                h_noise[5] = (unsigned int)u1_41;
                                h_noise[6] = (unsigned int)(u0_41 >> 32ull) ^ h_noise[7] ^ key1_1;
                                h_noise[7] = (unsigned int)u0_41;
                                unsigned long long u0_42 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long u1_42 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(u1_42 >> 32ull) ^ h_noise[9] ^ key0_1;
                                h_noise[9] = (unsigned int)u1_42;
                                h_noise[10] = (unsigned int)(u0_42 >> 32ull) ^ h_noise[11] ^ key1_1;
                                h_noise[11] = (unsigned int)u0_42;
                                unsigned long long u0_43 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long u1_43 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(u1_43 >> 32ull) ^ h_noise[13] ^ key0_1;
                                h_noise[13] = (unsigned int)u1_43;
                                h_noise[14] = (unsigned int)(u0_43 >> 32ull) ^ h_noise[15] ^ key1_1;
                                h_noise[15] = (unsigned int)u0_43;
                                key0_1 = key0_1 + 2654435769u;
                                key1_1 = key1_1 + 3144134277u;
                                #pragma unroll 1
                                for (int _round = 5; _round < philox_rounds; _round++) {
                                    unsigned long long u0_44 = (unsigned long long)h_noise[0] * 3528531795ull;
                                    unsigned long long u1_44 = (unsigned long long)h_noise[2] * 3449720151ull;
                                    h_noise[0] = (unsigned int)(u1_44 >> 32ull) ^ h_noise[1] ^ key0_1;
                                    h_noise[1] = (unsigned int)u1_44;
                                    h_noise[2] = (unsigned int)(u0_44 >> 32ull) ^ h_noise[3] ^ key1_1;
                                    h_noise[3] = (unsigned int)u0_44;
                                    unsigned long long u0_45 = (unsigned long long)h_noise[4] * 3528531795ull;
                                    unsigned long long u1_45 = (unsigned long long)h_noise[6] * 3449720151ull;
                                    h_noise[4] = (unsigned int)(u1_45 >> 32ull) ^ h_noise[5] ^ key0_1;
                                    h_noise[5] = (unsigned int)u1_45;
                                    h_noise[6] = (unsigned int)(u0_45 >> 32ull) ^ h_noise[7] ^ key1_1;
                                    h_noise[7] = (unsigned int)u0_45;
                                    unsigned long long u0_46 = (unsigned long long)h_noise[8] * 3528531795ull;
                                    unsigned long long u1_46 = (unsigned long long)h_noise[10] * 3449720151ull;
                                    h_noise[8] = (unsigned int)(u1_46 >> 32ull) ^ h_noise[9] ^ key0_1;
                                    h_noise[9] = (unsigned int)u1_46;
                                    h_noise[10] = (unsigned int)(u0_46 >> 32ull) ^ h_noise[11] ^ key1_1;
                                    h_noise[11] = (unsigned int)u0_46;
                                    unsigned long long u0_47 = (unsigned long long)h_noise[12] * 3528531795ull;
                                    unsigned long long u1_47 = (unsigned long long)h_noise[14] * 3449720151ull;
                                    h_noise[12] = (unsigned int)(u1_47 >> 32ull) ^ h_noise[13] ^ key0_1;
                                    h_noise[13] = (unsigned int)u1_47;
                                    h_noise[14] = (unsigned int)(u0_47 >> 32ull) ^ h_noise[15] ^ key1_1;
                                    h_noise[15] = (unsigned int)u0_47;
                                    key0_1 = key0_1 + 2654435769u;
                                    key1_1 = key1_1 + 3144134277u;
                                }
                                unsigned int slo_15 = __as_u32(mul_f32_rz_noftz(S[0], __uint_as_float(125829120)));
                                unsigned int shi_15 = __as_u32(mul_f32_rz_noftz(S[1], __uint_as_float(125829120)));
                                unsigned int tlo_15 = slo_15 + (h_noise[0] & 8191) & 4294959104u;
                                unsigned int thi_15 = shi_15 + ((h_noise[0] & 536805376) >> 16) & 4294959104u;
                                float flo_15;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_15) : "f"(__uint_as_float(tlo_15)), "f"(__uint_as_float(2004877312)));
                                float fhi_15;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_15) : "f"(__uint_as_float(thi_15)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_15;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_15) : "f"(fhi_15), "f"(flo_15));
                                h_words[0] = word_15;
                                unsigned int slo_15_1 = __as_u32(mul_f32_rz_noftz(S[2], __uint_as_float(125829120)));
                                unsigned int shi_15_1 = __as_u32(mul_f32_rz_noftz(S[3], __uint_as_float(125829120)));
                                unsigned int tlo_15_1 = slo_15_1 + (h_noise[1] & 8191) & 4294959104u;
                                unsigned int thi_15_1 = shi_15_1 + ((h_noise[1] & 536805376) >> 16) & 4294959104u;
                                float flo_15_1;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_15_1) : "f"(__uint_as_float(tlo_15_1)), "f"(__uint_as_float(2004877312)));
                                float fhi_15_1;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_15_1) : "f"(__uint_as_float(thi_15_1)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_15_1;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_15_1) : "f"(fhi_15_1), "f"(flo_15_1));
                                h_words[1] = word_15_1;
                                reinterpret_cast<int2*>(state + (write_rows_base))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_16 = __as_u32(mul_f32_rz_noftz(S[8], __uint_as_float(125829120)));
                                unsigned int shi_16 = __as_u32(mul_f32_rz_noftz(S[9], __uint_as_float(125829120)));
                                unsigned int tlo_16 = slo_16 + (h_noise[2] & 8191) & 4294959104u;
                                unsigned int thi_16 = shi_16 + ((h_noise[2] & 536805376) >> 16) & 4294959104u;
                                float flo_16;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_16) : "f"(__uint_as_float(tlo_16)), "f"(__uint_as_float(2004877312)));
                                float fhi_16;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_16) : "f"(__uint_as_float(thi_16)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_16;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_16) : "f"(fhi_16), "f"(flo_16));
                                h_words[0] = word_16;
                                unsigned int slo_17 = __as_u32(mul_f32_rz_noftz(S[10], __uint_as_float(125829120)));
                                unsigned int shi_17 = __as_u32(mul_f32_rz_noftz(S[11], __uint_as_float(125829120)));
                                unsigned int tlo_17 = slo_17 + (h_noise[3] & 8191) & 4294959104u;
                                unsigned int thi_17 = shi_17 + ((h_noise[3] & 536805376) >> 16) & 4294959104u;
                                float flo_17;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_17) : "f"(__uint_as_float(tlo_17)), "f"(__uint_as_float(2004877312)));
                                float fhi_17;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_17) : "f"(__uint_as_float(thi_17)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_17;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_17) : "f"(fhi_17), "f"(flo_17));
                                h_words[1] = word_17;
                                reinterpret_cast<int2*>(state + (write_rows_base + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_18 = __as_u32(mul_f32_rz_noftz(S[4], __uint_as_float(125829120)));
                                unsigned int shi_18 = __as_u32(mul_f32_rz_noftz(S[5], __uint_as_float(125829120)));
                                unsigned int tlo_18 = slo_18 + (h_noise[4] & 8191) & 4294959104u;
                                unsigned int thi_18 = shi_18 + ((h_noise[4] & 536805376) >> 16) & 4294959104u;
                                float flo_18;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_18) : "f"(__uint_as_float(tlo_18)), "f"(__uint_as_float(2004877312)));
                                float fhi_18;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_18) : "f"(__uint_as_float(thi_18)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_18;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_18) : "f"(fhi_18), "f"(flo_18));
                                h_words[0] = word_18;
                                unsigned int slo_19 = __as_u32(mul_f32_rz_noftz(S[6], __uint_as_float(125829120)));
                                unsigned int shi_19 = __as_u32(mul_f32_rz_noftz(S[7], __uint_as_float(125829120)));
                                unsigned int tlo_19 = slo_19 + (h_noise[5] & 8191) & 4294959104u;
                                unsigned int thi_19 = shi_19 + ((h_noise[5] & 536805376) >> 16) & 4294959104u;
                                float flo_19;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_19) : "f"(__uint_as_float(tlo_19)), "f"(__uint_as_float(2004877312)));
                                float fhi_19;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_19) : "f"(__uint_as_float(thi_19)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_19;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_19) : "f"(fhi_19), "f"(flo_19));
                                h_words[1] = word_19;
                                reinterpret_cast<int2*>(state + (write_rows_base + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_20 = __as_u32(mul_f32_rz_noftz(S[12], __uint_as_float(125829120)));
                                unsigned int shi_20 = __as_u32(mul_f32_rz_noftz(S[13], __uint_as_float(125829120)));
                                unsigned int tlo_20 = slo_20 + (h_noise[6] & 8191) & 4294959104u;
                                unsigned int thi_20 = shi_20 + ((h_noise[6] & 536805376) >> 16) & 4294959104u;
                                float flo_20;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_20) : "f"(__uint_as_float(tlo_20)), "f"(__uint_as_float(2004877312)));
                                float fhi_20;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_20) : "f"(__uint_as_float(thi_20)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_20;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_20) : "f"(fhi_20), "f"(flo_20));
                                h_words[0] = word_20;
                                unsigned int slo_21 = __as_u32(mul_f32_rz_noftz(S[14], __uint_as_float(125829120)));
                                unsigned int shi_21 = __as_u32(mul_f32_rz_noftz(S[15], __uint_as_float(125829120)));
                                unsigned int tlo_21 = slo_21 + (h_noise[7] & 8191) & 4294959104u;
                                unsigned int thi_21 = shi_21 + ((h_noise[7] & 536805376) >> 16) & 4294959104u;
                                float flo_21;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_21) : "f"(__uint_as_float(tlo_21)), "f"(__uint_as_float(2004877312)));
                                float fhi_21;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_21) : "f"(__uint_as_float(thi_21)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_21;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_21) : "f"(fhi_21), "f"(flo_21));
                                h_words[1] = word_21;
                                reinterpret_cast<int2*>(state + (write_rows_base + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_22 = __as_u32(mul_f32_rz_noftz(S[16], __uint_as_float(125829120)));
                                unsigned int shi_22 = __as_u32(mul_f32_rz_noftz(S[17], __uint_as_float(125829120)));
                                unsigned int tlo_22 = slo_22 + (h_noise[8] & 8191) & 4294959104u;
                                unsigned int thi_22 = shi_22 + ((h_noise[8] & 536805376) >> 16) & 4294959104u;
                                float flo_22;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_22) : "f"(__uint_as_float(tlo_22)), "f"(__uint_as_float(2004877312)));
                                float fhi_22;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_22) : "f"(__uint_as_float(thi_22)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_22;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_22) : "f"(fhi_22), "f"(flo_22));
                                h_words[0] = word_22;
                                unsigned int slo_23 = __as_u32(mul_f32_rz_noftz(S[18], __uint_as_float(125829120)));
                                unsigned int shi_23 = __as_u32(mul_f32_rz_noftz(S[19], __uint_as_float(125829120)));
                                unsigned int tlo_23 = slo_23 + (h_noise[9] & 8191) & 4294959104u;
                                unsigned int thi_23 = shi_23 + ((h_noise[9] & 536805376) >> 16) & 4294959104u;
                                float flo_23;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_23) : "f"(__uint_as_float(tlo_23)), "f"(__uint_as_float(2004877312)));
                                float fhi_23;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_23) : "f"(__uint_as_float(thi_23)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_23;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_23) : "f"(fhi_23), "f"(flo_23));
                                h_words[1] = word_23;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_24 = __as_u32(mul_f32_rz_noftz(S[24], __uint_as_float(125829120)));
                                unsigned int shi_24 = __as_u32(mul_f32_rz_noftz(S[25], __uint_as_float(125829120)));
                                unsigned int tlo_24 = slo_24 + (h_noise[10] & 8191) & 4294959104u;
                                unsigned int thi_24 = shi_24 + ((h_noise[10] & 536805376) >> 16) & 4294959104u;
                                float flo_24;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_24) : "f"(__uint_as_float(tlo_24)), "f"(__uint_as_float(2004877312)));
                                float fhi_24;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_24) : "f"(__uint_as_float(thi_24)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_24;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_24) : "f"(fhi_24), "f"(flo_24));
                                h_words[0] = word_24;
                                unsigned int slo_25 = __as_u32(mul_f32_rz_noftz(S[26], __uint_as_float(125829120)));
                                unsigned int shi_25 = __as_u32(mul_f32_rz_noftz(S[27], __uint_as_float(125829120)));
                                unsigned int tlo_25 = slo_25 + (h_noise[11] & 8191) & 4294959104u;
                                unsigned int thi_25 = shi_25 + ((h_noise[11] & 536805376) >> 16) & 4294959104u;
                                float flo_25;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_25) : "f"(__uint_as_float(tlo_25)), "f"(__uint_as_float(2004877312)));
                                float fhi_25;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_25) : "f"(__uint_as_float(thi_25)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_25;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_25) : "f"(fhi_25), "f"(flo_25));
                                h_words[1] = word_25;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_26 = __as_u32(mul_f32_rz_noftz(S[20], __uint_as_float(125829120)));
                                unsigned int shi_26 = __as_u32(mul_f32_rz_noftz(S[21], __uint_as_float(125829120)));
                                unsigned int tlo_26 = slo_26 + (h_noise[12] & 8191) & 4294959104u;
                                unsigned int thi_26 = shi_26 + ((h_noise[12] & 536805376) >> 16) & 4294959104u;
                                float flo_26;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_26) : "f"(__uint_as_float(tlo_26)), "f"(__uint_as_float(2004877312)));
                                float fhi_26;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_26) : "f"(__uint_as_float(thi_26)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_26;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_26) : "f"(fhi_26), "f"(flo_26));
                                h_words[0] = word_26;
                                unsigned int slo_27 = __as_u32(mul_f32_rz_noftz(S[22], __uint_as_float(125829120)));
                                unsigned int shi_27 = __as_u32(mul_f32_rz_noftz(S[23], __uint_as_float(125829120)));
                                unsigned int tlo_27 = slo_27 + (h_noise[13] & 8191) & 4294959104u;
                                unsigned int thi_27 = shi_27 + ((h_noise[13] & 536805376) >> 16) & 4294959104u;
                                float flo_27;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_27) : "f"(__uint_as_float(tlo_27)), "f"(__uint_as_float(2004877312)));
                                float fhi_27;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_27) : "f"(__uint_as_float(thi_27)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_27;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_27) : "f"(fhi_27), "f"(flo_27));
                                h_words[1] = word_27;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                                unsigned int slo_28 = __as_u32(mul_f32_rz_noftz(S[28], __uint_as_float(125829120)));
                                unsigned int shi_28 = __as_u32(mul_f32_rz_noftz(S[29], __uint_as_float(125829120)));
                                unsigned int tlo_28 = slo_28 + (h_noise[14] & 8191) & 4294959104u;
                                unsigned int thi_28 = shi_28 + ((h_noise[14] & 536805376) >> 16) & 4294959104u;
                                float flo_28;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_28) : "f"(__uint_as_float(tlo_28)), "f"(__uint_as_float(2004877312)));
                                float fhi_28;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_28) : "f"(__uint_as_float(thi_28)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_28;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_28) : "f"(fhi_28), "f"(flo_28));
                                h_words[0] = word_28;
                                unsigned int slo_29 = __as_u32(mul_f32_rz_noftz(S[30], __uint_as_float(125829120)));
                                unsigned int shi_29 = __as_u32(mul_f32_rz_noftz(S[31], __uint_as_float(125829120)));
                                unsigned int tlo_29 = slo_29 + (h_noise[15] & 8191) & 4294959104u;
                                unsigned int thi_29 = shi_29 + ((h_noise[15] & 536805376) >> 16) & 4294959104u;
                                float flo_29;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(flo_29) : "f"(__uint_as_float(tlo_29)), "f"(__uint_as_float(2004877312)));
                                float fhi_29;
                                asm("mul.rn.f32 %0, %1, %2;" : "=f"(fhi_29) : "f"(__uint_as_float(thi_29)), "f"(__uint_as_float(2004877312)));
                                uint32_t word_29;
                                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(word_29) : "f"(fhi_29), "f"(flo_29));
                                h_words[1] = word_29;
                                reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            }
                        } else {
                            unsigned int key0_2 = seed_lo;
                            unsigned int key1_2 = seed_hi;
                            long long o_0 = noise_at;
                            unsigned long long p0_8 = (unsigned long long)(unsigned int)o_0 * 3528531795ull;
                            h_noise[0] = (unsigned int)(o_0 >> 32ll) ^ key0_2;
                            h_noise[2] = (unsigned int)(p0_8 >> 32ull) ^ key1_2;
                            h_noise[3] = (unsigned int)p0_8;
                            long long o_1 = noise_at + 32ll;
                            unsigned long long p0_9 = (unsigned long long)(unsigned int)o_1 * 3528531795ull;
                            h_noise[4] = (unsigned int)(o_1 >> 32ll) ^ key0_2;
                            h_noise[6] = (unsigned int)(p0_9 >> 32ull) ^ key1_2;
                            h_noise[7] = (unsigned int)p0_9;
                            long long o_2 = noise_at + state_stride_p2;
                            unsigned long long p0_10 = (unsigned long long)(unsigned int)o_2 * 3528531795ull;
                            h_noise[8] = (unsigned int)(o_2 >> 32ll) ^ key0_2;
                            h_noise[10] = (unsigned int)(p0_10 >> 32ull) ^ key1_2;
                            h_noise[11] = (unsigned int)p0_10;
                            long long o_3 = noise_at + state_stride_p2 + 32ll;
                            unsigned long long p0_11 = (unsigned long long)(unsigned int)o_3 * 3528531795ull;
                            h_noise[12] = (unsigned int)(o_3 >> 32ll) ^ key0_2;
                            h_noise[14] = (unsigned int)(p0_11 >> 32ull) ^ key1_2;
                            h_noise[15] = (unsigned int)p0_11;
                            key0_2 = key0_2 + 2654435769u;
                            key1_2 = key1_2 + 3144134277u;
                            unsigned long long q0_0 = (unsigned long long)h_noise[0] * 3528531795ull;
                            unsigned long long q1_8 = (unsigned long long)h_noise[2] * 3449720151ull;
                            h_noise[0] = (unsigned int)(q1_8 >> 32ull) ^ key0_2;
                            h_noise[1] = (unsigned int)q1_8;
                            h_noise[2] = (unsigned int)(q0_0 >> 32ull) ^ h_noise[3] ^ key1_2;
                            h_noise[3] = (unsigned int)q0_0;
                            unsigned long long q0_1 = (unsigned long long)h_noise[4] * 3528531795ull;
                            unsigned long long q1_9 = (unsigned long long)h_noise[6] * 3449720151ull;
                            h_noise[4] = (unsigned int)(q1_9 >> 32ull) ^ key0_2;
                            h_noise[5] = (unsigned int)q1_9;
                            h_noise[6] = (unsigned int)(q0_1 >> 32ull) ^ h_noise[7] ^ key1_2;
                            h_noise[7] = (unsigned int)q0_1;
                            unsigned long long q0_2 = (unsigned long long)h_noise[8] * 3528531795ull;
                            unsigned long long q1_10 = (unsigned long long)h_noise[10] * 3449720151ull;
                            h_noise[8] = (unsigned int)(q1_10 >> 32ull) ^ key0_2;
                            h_noise[9] = (unsigned int)q1_10;
                            h_noise[10] = (unsigned int)(q0_2 >> 32ull) ^ h_noise[11] ^ key1_2;
                            h_noise[11] = (unsigned int)q0_2;
                            unsigned long long q0_3 = (unsigned long long)h_noise[12] * 3528531795ull;
                            unsigned long long q1_11 = (unsigned long long)h_noise[14] * 3449720151ull;
                            h_noise[12] = (unsigned int)(q1_11 >> 32ull) ^ key0_2;
                            h_noise[13] = (unsigned int)q1_11;
                            h_noise[14] = (unsigned int)(q0_3 >> 32ull) ^ h_noise[15] ^ key1_2;
                            h_noise[15] = (unsigned int)q0_3;
                            key0_2 = key0_2 + 2654435769u;
                            key1_2 = key1_2 + 3144134277u;
                            unsigned long long s0_0 = (unsigned long long)h_noise[0] * 3528531795ull;
                            unsigned long long s1_0 = (unsigned long long)h_noise[2] * 3449720151ull;
                            h_noise[0] = (unsigned int)(s1_0 >> 32ull) ^ h_noise[1] ^ key0_2;
                            h_noise[1] = (unsigned int)s1_0;
                            h_noise[2] = (unsigned int)(s0_0 >> 32ull) ^ h_noise[3] ^ key1_2;
                            h_noise[3] = (unsigned int)s0_0;
                            unsigned long long s0_1 = (unsigned long long)h_noise[4] * 3528531795ull;
                            unsigned long long s1_1 = (unsigned long long)h_noise[6] * 3449720151ull;
                            h_noise[4] = (unsigned int)(s1_1 >> 32ull) ^ h_noise[5] ^ key0_2;
                            h_noise[5] = (unsigned int)s1_1;
                            h_noise[6] = (unsigned int)(s0_1 >> 32ull) ^ h_noise[7] ^ key1_2;
                            h_noise[7] = (unsigned int)s0_1;
                            unsigned long long s0_2 = (unsigned long long)h_noise[8] * 3528531795ull;
                            unsigned long long s1_2 = (unsigned long long)h_noise[10] * 3449720151ull;
                            h_noise[8] = (unsigned int)(s1_2 >> 32ull) ^ h_noise[9] ^ key0_2;
                            h_noise[9] = (unsigned int)s1_2;
                            h_noise[10] = (unsigned int)(s0_2 >> 32ull) ^ h_noise[11] ^ key1_2;
                            h_noise[11] = (unsigned int)s0_2;
                            unsigned long long s0_3 = (unsigned long long)h_noise[12] * 3528531795ull;
                            unsigned long long s1_3 = (unsigned long long)h_noise[14] * 3449720151ull;
                            h_noise[12] = (unsigned int)(s1_3 >> 32ull) ^ h_noise[13] ^ key0_2;
                            h_noise[13] = (unsigned int)s1_3;
                            h_noise[14] = (unsigned int)(s0_3 >> 32ull) ^ h_noise[15] ^ key1_2;
                            h_noise[15] = (unsigned int)s0_3;
                            key0_2 = key0_2 + 2654435769u;
                            key1_2 = key1_2 + 3144134277u;
                            unsigned long long s0_4 = (unsigned long long)h_noise[0] * 3528531795ull;
                            unsigned long long s1_4 = (unsigned long long)h_noise[2] * 3449720151ull;
                            h_noise[0] = (unsigned int)(s1_4 >> 32ull) ^ h_noise[1] ^ key0_2;
                            h_noise[1] = (unsigned int)s1_4;
                            h_noise[2] = (unsigned int)(s0_4 >> 32ull) ^ h_noise[3] ^ key1_2;
                            h_noise[3] = (unsigned int)s0_4;
                            unsigned long long s0_5 = (unsigned long long)h_noise[4] * 3528531795ull;
                            unsigned long long s1_5 = (unsigned long long)h_noise[6] * 3449720151ull;
                            h_noise[4] = (unsigned int)(s1_5 >> 32ull) ^ h_noise[5] ^ key0_2;
                            h_noise[5] = (unsigned int)s1_5;
                            h_noise[6] = (unsigned int)(s0_5 >> 32ull) ^ h_noise[7] ^ key1_2;
                            h_noise[7] = (unsigned int)s0_5;
                            unsigned long long s0_6 = (unsigned long long)h_noise[8] * 3528531795ull;
                            unsigned long long s1_6 = (unsigned long long)h_noise[10] * 3449720151ull;
                            h_noise[8] = (unsigned int)(s1_6 >> 32ull) ^ h_noise[9] ^ key0_2;
                            h_noise[9] = (unsigned int)s1_6;
                            h_noise[10] = (unsigned int)(s0_6 >> 32ull) ^ h_noise[11] ^ key1_2;
                            h_noise[11] = (unsigned int)s0_6;
                            unsigned long long s0_7 = (unsigned long long)h_noise[12] * 3528531795ull;
                            unsigned long long s1_7 = (unsigned long long)h_noise[14] * 3449720151ull;
                            h_noise[12] = (unsigned int)(s1_7 >> 32ull) ^ h_noise[13] ^ key0_2;
                            h_noise[13] = (unsigned int)s1_7;
                            h_noise[14] = (unsigned int)(s0_7 >> 32ull) ^ h_noise[15] ^ key1_2;
                            h_noise[15] = (unsigned int)s0_7;
                            key0_2 = key0_2 + 2654435769u;
                            key1_2 = key1_2 + 3144134277u;
                            unsigned long long s0_8 = (unsigned long long)h_noise[0] * 3528531795ull;
                            unsigned long long s1_8 = (unsigned long long)h_noise[2] * 3449720151ull;
                            h_noise[0] = (unsigned int)(s1_8 >> 32ull) ^ h_noise[1] ^ key0_2;
                            h_noise[1] = (unsigned int)s1_8;
                            h_noise[2] = (unsigned int)(s0_8 >> 32ull) ^ h_noise[3] ^ key1_2;
                            h_noise[3] = (unsigned int)s0_8;
                            unsigned long long s0_9 = (unsigned long long)h_noise[4] * 3528531795ull;
                            unsigned long long s1_9 = (unsigned long long)h_noise[6] * 3449720151ull;
                            h_noise[4] = (unsigned int)(s1_9 >> 32ull) ^ h_noise[5] ^ key0_2;
                            h_noise[5] = (unsigned int)s1_9;
                            h_noise[6] = (unsigned int)(s0_9 >> 32ull) ^ h_noise[7] ^ key1_2;
                            h_noise[7] = (unsigned int)s0_9;
                            unsigned long long s0_10 = (unsigned long long)h_noise[8] * 3528531795ull;
                            unsigned long long s1_10 = (unsigned long long)h_noise[10] * 3449720151ull;
                            h_noise[8] = (unsigned int)(s1_10 >> 32ull) ^ h_noise[9] ^ key0_2;
                            h_noise[9] = (unsigned int)s1_10;
                            h_noise[10] = (unsigned int)(s0_10 >> 32ull) ^ h_noise[11] ^ key1_2;
                            h_noise[11] = (unsigned int)s0_10;
                            unsigned long long s0_11 = (unsigned long long)h_noise[12] * 3528531795ull;
                            unsigned long long s1_11 = (unsigned long long)h_noise[14] * 3449720151ull;
                            h_noise[12] = (unsigned int)(s1_11 >> 32ull) ^ h_noise[13] ^ key0_2;
                            h_noise[13] = (unsigned int)s1_11;
                            h_noise[14] = (unsigned int)(s0_11 >> 32ull) ^ h_noise[15] ^ key1_2;
                            h_noise[15] = (unsigned int)s0_11;
                            key0_2 = key0_2 + 2654435769u;
                            key1_2 = key1_2 + 3144134277u;
                            #pragma unroll 1
                            for (int _round_1 = 5; _round_1 < philox_rounds; _round_1++) {
                                unsigned long long t0_0 = (unsigned long long)h_noise[0] * 3528531795ull;
                                unsigned long long t1_0 = (unsigned long long)h_noise[2] * 3449720151ull;
                                h_noise[0] = (unsigned int)(t1_0 >> 32ull) ^ h_noise[1] ^ key0_2;
                                h_noise[1] = (unsigned int)t1_0;
                                h_noise[2] = (unsigned int)(t0_0 >> 32ull) ^ h_noise[3] ^ key1_2;
                                h_noise[3] = (unsigned int)t0_0;
                                unsigned long long t0_1 = (unsigned long long)h_noise[4] * 3528531795ull;
                                unsigned long long t1_1 = (unsigned long long)h_noise[6] * 3449720151ull;
                                h_noise[4] = (unsigned int)(t1_1 >> 32ull) ^ h_noise[5] ^ key0_2;
                                h_noise[5] = (unsigned int)t1_1;
                                h_noise[6] = (unsigned int)(t0_1 >> 32ull) ^ h_noise[7] ^ key1_2;
                                h_noise[7] = (unsigned int)t0_1;
                                unsigned long long t0_2 = (unsigned long long)h_noise[8] * 3528531795ull;
                                unsigned long long t1_2 = (unsigned long long)h_noise[10] * 3449720151ull;
                                h_noise[8] = (unsigned int)(t1_2 >> 32ull) ^ h_noise[9] ^ key0_2;
                                h_noise[9] = (unsigned int)t1_2;
                                h_noise[10] = (unsigned int)(t0_2 >> 32ull) ^ h_noise[11] ^ key1_2;
                                h_noise[11] = (unsigned int)t0_2;
                                unsigned long long t0_3 = (unsigned long long)h_noise[12] * 3528531795ull;
                                unsigned long long t1_3 = (unsigned long long)h_noise[14] * 3449720151ull;
                                h_noise[12] = (unsigned int)(t1_3 >> 32ull) ^ h_noise[13] ^ key0_2;
                                h_noise[13] = (unsigned int)t1_3;
                                h_noise[14] = (unsigned int)(t0_3 >> 32ull) ^ h_noise[15] ^ key1_2;
                                h_noise[15] = (unsigned int)t0_3;
                                key0_2 = key0_2 + 2654435769u;
                                key1_2 = key1_2 + 3144134277u;
                            }
                            float _abs_295;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_295) : "f"(S[0]));
                            unsigned int s = __as_u32(mul_f32_rz_noftz(_abs_295, __uint_as_float(125829120)));
                            unsigned int _min_296 = ((s) < (260046848) ? (s) : (260046848));
                            unsigned int h_0 = _min_296 + (h_noise[0] & 8191) >> 13;
                            unsigned int mag = ((s <= 2139095040) ? h_0 : 32256);
                            float _abs_297;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_297) : "f"(S[1]));
                            unsigned int s_0 = __as_u32(mul_f32_rz_noftz(_abs_297, __uint_as_float(125829120)));
                            unsigned int _min_298 = ((s_0) < (260046848) ? (s_0) : (260046848));
                            unsigned int h_1 = _min_298 + ((h_noise[0] & 536805376) >> 16) >> 13;
                            unsigned int mag_0 = ((s_0 <= 2139095040) ? h_1 : 32256);
                            uint32_t mags;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags) : "r"(mag), "r"(mag_0));
                            uint32_t signs;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs) : "r"(__as_u32(S[0])), "r"(__as_u32(S[1])));
                            unsigned int word_30 = signs & 2147516416u | mags;
                            h_words[0] = word_30;
                            float _abs_299;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_299) : "f"(S[2]));
                            unsigned int s_1 = __as_u32(mul_f32_rz_noftz(_abs_299, __uint_as_float(125829120)));
                            unsigned int _min_300 = ((s_1) < (260046848) ? (s_1) : (260046848));
                            unsigned int h_2 = _min_300 + (h_noise[1] & 8191) >> 13;
                            unsigned int mag_1 = ((s_1 <= 2139095040) ? h_2 : 32256);
                            float _abs_301;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_301) : "f"(S[3]));
                            unsigned int s_2 = __as_u32(mul_f32_rz_noftz(_abs_301, __uint_as_float(125829120)));
                            unsigned int _min_302 = ((s_2) < (260046848) ? (s_2) : (260046848));
                            unsigned int h_3 = _min_302 + ((h_noise[1] & 536805376) >> 16) >> 13;
                            unsigned int mag_2 = ((s_2 <= 2139095040) ? h_3 : 32256);
                            uint32_t mags_0;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_0) : "r"(mag_1), "r"(mag_2));
                            uint32_t signs_0;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_0) : "r"(__as_u32(S[2])), "r"(__as_u32(S[3])));
                            unsigned int word_30_1 = signs_0 & 2147516416u | mags_0;
                            h_words[1] = word_30_1;
                            reinterpret_cast<int2*>(state + (write_rows_base))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_303;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_303) : "f"(S[8]));
                            unsigned int s_3 = __as_u32(mul_f32_rz_noftz(_abs_303, __uint_as_float(125829120)));
                            unsigned int _min_304 = ((s_3) < (260046848) ? (s_3) : (260046848));
                            unsigned int h_4 = _min_304 + (h_noise[2] & 8191) >> 13;
                            unsigned int mag_3 = ((s_3 <= 2139095040) ? h_4 : 32256);
                            float _abs_305;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_305) : "f"(S[9]));
                            unsigned int s_4 = __as_u32(mul_f32_rz_noftz(_abs_305, __uint_as_float(125829120)));
                            unsigned int _min_306 = ((s_4) < (260046848) ? (s_4) : (260046848));
                            unsigned int h_5 = _min_306 + ((h_noise[2] & 536805376) >> 16) >> 13;
                            unsigned int mag_4 = ((s_4 <= 2139095040) ? h_5 : 32256);
                            uint32_t mags_1;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_1) : "r"(mag_3), "r"(mag_4));
                            uint32_t signs_1;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_1) : "r"(__as_u32(S[8])), "r"(__as_u32(S[9])));
                            unsigned int word_31 = signs_1 & 2147516416u | mags_1;
                            h_words[0] = word_31;
                            float _abs_307;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_307) : "f"(S[10]));
                            unsigned int s_5 = __as_u32(mul_f32_rz_noftz(_abs_307, __uint_as_float(125829120)));
                            unsigned int _min_308 = ((s_5) < (260046848) ? (s_5) : (260046848));
                            unsigned int h_6 = _min_308 + (h_noise[3] & 8191) >> 13;
                            unsigned int mag_5 = ((s_5 <= 2139095040) ? h_6 : 32256);
                            float _abs_309;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_309) : "f"(S[11]));
                            unsigned int s_6 = __as_u32(mul_f32_rz_noftz(_abs_309, __uint_as_float(125829120)));
                            unsigned int _min_310 = ((s_6) < (260046848) ? (s_6) : (260046848));
                            unsigned int h_7 = _min_310 + ((h_noise[3] & 536805376) >> 16) >> 13;
                            unsigned int mag_6 = ((s_6 <= 2139095040) ? h_7 : 32256);
                            uint32_t mags_2;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_2) : "r"(mag_5), "r"(mag_6));
                            uint32_t signs_2;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_2) : "r"(__as_u32(S[10])), "r"(__as_u32(S[11])));
                            unsigned int word_32 = signs_2 & 2147516416u | mags_2;
                            h_words[1] = word_32;
                            reinterpret_cast<int2*>(state + (write_rows_base + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_311;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_311) : "f"(S[4]));
                            unsigned int s_7 = __as_u32(mul_f32_rz_noftz(_abs_311, __uint_as_float(125829120)));
                            unsigned int _min_312 = ((s_7) < (260046848) ? (s_7) : (260046848));
                            unsigned int h_8 = _min_312 + (h_noise[4] & 8191) >> 13;
                            unsigned int mag_7 = ((s_7 <= 2139095040) ? h_8 : 32256);
                            float _abs_313;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_313) : "f"(S[5]));
                            unsigned int s_8 = __as_u32(mul_f32_rz_noftz(_abs_313, __uint_as_float(125829120)));
                            unsigned int _min_314 = ((s_8) < (260046848) ? (s_8) : (260046848));
                            unsigned int h_9 = _min_314 + ((h_noise[4] & 536805376) >> 16) >> 13;
                            unsigned int mag_8 = ((s_8 <= 2139095040) ? h_9 : 32256);
                            uint32_t mags_3;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_3) : "r"(mag_7), "r"(mag_8));
                            uint32_t signs_3;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_3) : "r"(__as_u32(S[4])), "r"(__as_u32(S[5])));
                            unsigned int word_33 = signs_3 & 2147516416u | mags_3;
                            h_words[0] = word_33;
                            float _abs_315;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_315) : "f"(S[6]));
                            unsigned int s_9 = __as_u32(mul_f32_rz_noftz(_abs_315, __uint_as_float(125829120)));
                            unsigned int _min_316 = ((s_9) < (260046848) ? (s_9) : (260046848));
                            unsigned int h_10 = _min_316 + (h_noise[5] & 8191) >> 13;
                            unsigned int mag_9 = ((s_9 <= 2139095040) ? h_10 : 32256);
                            float _abs_317;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_317) : "f"(S[7]));
                            unsigned int s_10 = __as_u32(mul_f32_rz_noftz(_abs_317, __uint_as_float(125829120)));
                            unsigned int _min_318 = ((s_10) < (260046848) ? (s_10) : (260046848));
                            unsigned int h_11 = _min_318 + ((h_noise[5] & 536805376) >> 16) >> 13;
                            unsigned int mag_10 = ((s_10 <= 2139095040) ? h_11 : 32256);
                            uint32_t mags_4;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_4) : "r"(mag_9), "r"(mag_10));
                            uint32_t signs_4;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_4) : "r"(__as_u32(S[6])), "r"(__as_u32(S[7])));
                            unsigned int word_34 = signs_4 & 2147516416u | mags_4;
                            h_words[1] = word_34;
                            reinterpret_cast<int2*>(state + (write_rows_base + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_319;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_319) : "f"(S[12]));
                            unsigned int s_11 = __as_u32(mul_f32_rz_noftz(_abs_319, __uint_as_float(125829120)));
                            unsigned int _min_320 = ((s_11) < (260046848) ? (s_11) : (260046848));
                            unsigned int h_12 = _min_320 + (h_noise[6] & 8191) >> 13;
                            unsigned int mag_11 = ((s_11 <= 2139095040) ? h_12 : 32256);
                            float _abs_321;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_321) : "f"(S[13]));
                            unsigned int s_12 = __as_u32(mul_f32_rz_noftz(_abs_321, __uint_as_float(125829120)));
                            unsigned int _min_322 = ((s_12) < (260046848) ? (s_12) : (260046848));
                            unsigned int h_13 = _min_322 + ((h_noise[6] & 536805376) >> 16) >> 13;
                            unsigned int mag_12 = ((s_12 <= 2139095040) ? h_13 : 32256);
                            uint32_t mags_5;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_5) : "r"(mag_11), "r"(mag_12));
                            uint32_t signs_5;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_5) : "r"(__as_u32(S[12])), "r"(__as_u32(S[13])));
                            unsigned int word_35 = signs_5 & 2147516416u | mags_5;
                            h_words[0] = word_35;
                            float _abs_323;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_323) : "f"(S[14]));
                            unsigned int s_13 = __as_u32(mul_f32_rz_noftz(_abs_323, __uint_as_float(125829120)));
                            unsigned int _min_324 = ((s_13) < (260046848) ? (s_13) : (260046848));
                            unsigned int h_14 = _min_324 + (h_noise[7] & 8191) >> 13;
                            unsigned int mag_13 = ((s_13 <= 2139095040) ? h_14 : 32256);
                            float _abs_325;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(S[15]));
                            unsigned int s_14 = __as_u32(mul_f32_rz_noftz(_abs_325, __uint_as_float(125829120)));
                            unsigned int _min_326 = ((s_14) < (260046848) ? (s_14) : (260046848));
                            unsigned int h_15 = _min_326 + ((h_noise[7] & 536805376) >> 16) >> 13;
                            unsigned int mag_14 = ((s_14 <= 2139095040) ? h_15 : 32256);
                            uint32_t mags_6;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_6) : "r"(mag_13), "r"(mag_14));
                            uint32_t signs_6;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_6) : "r"(__as_u32(S[14])), "r"(__as_u32(S[15])));
                            unsigned int word_36 = signs_6 & 2147516416u | mags_6;
                            h_words[1] = word_36;
                            reinterpret_cast<int2*>(state + (write_rows_base + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_327;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_327) : "f"(S[16]));
                            unsigned int s_15 = __as_u32(mul_f32_rz_noftz(_abs_327, __uint_as_float(125829120)));
                            unsigned int _min_328 = ((s_15) < (260046848) ? (s_15) : (260046848));
                            unsigned int h_16 = _min_328 + (h_noise[8] & 8191) >> 13;
                            unsigned int mag_15 = ((s_15 <= 2139095040) ? h_16 : 32256);
                            float _abs_329;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_329) : "f"(S[17]));
                            unsigned int s_16 = __as_u32(mul_f32_rz_noftz(_abs_329, __uint_as_float(125829120)));
                            unsigned int _min_330 = ((s_16) < (260046848) ? (s_16) : (260046848));
                            unsigned int h_17 = _min_330 + ((h_noise[8] & 536805376) >> 16) >> 13;
                            unsigned int mag_16 = ((s_16 <= 2139095040) ? h_17 : 32256);
                            uint32_t mags_7;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_7) : "r"(mag_15), "r"(mag_16));
                            uint32_t signs_7;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_7) : "r"(__as_u32(S[16])), "r"(__as_u32(S[17])));
                            unsigned int word_37 = signs_7 & 2147516416u | mags_7;
                            h_words[0] = word_37;
                            float _abs_331;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_331) : "f"(S[18]));
                            unsigned int s_17 = __as_u32(mul_f32_rz_noftz(_abs_331, __uint_as_float(125829120)));
                            unsigned int _min_332 = ((s_17) < (260046848) ? (s_17) : (260046848));
                            unsigned int h_18 = _min_332 + (h_noise[9] & 8191) >> 13;
                            unsigned int mag_17 = ((s_17 <= 2139095040) ? h_18 : 32256);
                            float _abs_333;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_333) : "f"(S[19]));
                            unsigned int s_18 = __as_u32(mul_f32_rz_noftz(_abs_333, __uint_as_float(125829120)));
                            unsigned int _min_334 = ((s_18) < (260046848) ? (s_18) : (260046848));
                            unsigned int h_19 = _min_334 + ((h_noise[9] & 536805376) >> 16) >> 13;
                            unsigned int mag_18 = ((s_18 <= 2139095040) ? h_19 : 32256);
                            uint32_t mags_8;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_8) : "r"(mag_17), "r"(mag_18));
                            uint32_t signs_8;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_8) : "r"(__as_u32(S[18])), "r"(__as_u32(S[19])));
                            unsigned int word_38 = signs_8 & 2147516416u | mags_8;
                            h_words[1] = word_38;
                            reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_335;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_335) : "f"(S[24]));
                            unsigned int s_19 = __as_u32(mul_f32_rz_noftz(_abs_335, __uint_as_float(125829120)));
                            unsigned int _min_336 = ((s_19) < (260046848) ? (s_19) : (260046848));
                            unsigned int h_20 = _min_336 + (h_noise[10] & 8191) >> 13;
                            unsigned int mag_19 = ((s_19 <= 2139095040) ? h_20 : 32256);
                            float _abs_337;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_337) : "f"(S[25]));
                            unsigned int s_20 = __as_u32(mul_f32_rz_noftz(_abs_337, __uint_as_float(125829120)));
                            unsigned int _min_338 = ((s_20) < (260046848) ? (s_20) : (260046848));
                            unsigned int h_21 = _min_338 + ((h_noise[10] & 536805376) >> 16) >> 13;
                            unsigned int mag_20 = ((s_20 <= 2139095040) ? h_21 : 32256);
                            uint32_t mags_9;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_9) : "r"(mag_19), "r"(mag_20));
                            uint32_t signs_9;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_9) : "r"(__as_u32(S[24])), "r"(__as_u32(S[25])));
                            unsigned int word_39 = signs_9 & 2147516416u | mags_9;
                            h_words[0] = word_39;
                            float _abs_339;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_339) : "f"(S[26]));
                            unsigned int s_21 = __as_u32(mul_f32_rz_noftz(_abs_339, __uint_as_float(125829120)));
                            unsigned int _min_340 = ((s_21) < (260046848) ? (s_21) : (260046848));
                            unsigned int h_22 = _min_340 + (h_noise[11] & 8191) >> 13;
                            unsigned int mag_21 = ((s_21 <= 2139095040) ? h_22 : 32256);
                            float _abs_341;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_341) : "f"(S[27]));
                            unsigned int s_22 = __as_u32(mul_f32_rz_noftz(_abs_341, __uint_as_float(125829120)));
                            unsigned int _min_342 = ((s_22) < (260046848) ? (s_22) : (260046848));
                            unsigned int h_23 = _min_342 + ((h_noise[11] & 536805376) >> 16) >> 13;
                            unsigned int mag_22 = ((s_22 <= 2139095040) ? h_23 : 32256);
                            uint32_t mags_10;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_10) : "r"(mag_21), "r"(mag_22));
                            uint32_t signs_10;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_10) : "r"(__as_u32(S[26])), "r"(__as_u32(S[27])));
                            unsigned int word_40 = signs_10 & 2147516416u | mags_10;
                            h_words[1] = word_40;
                            reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_343;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_343) : "f"(S[20]));
                            unsigned int s_23 = __as_u32(mul_f32_rz_noftz(_abs_343, __uint_as_float(125829120)));
                            unsigned int _min_344 = ((s_23) < (260046848) ? (s_23) : (260046848));
                            unsigned int h_24 = _min_344 + (h_noise[12] & 8191) >> 13;
                            unsigned int mag_23 = ((s_23 <= 2139095040) ? h_24 : 32256);
                            float _abs_345;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_345) : "f"(S[21]));
                            unsigned int s_24 = __as_u32(mul_f32_rz_noftz(_abs_345, __uint_as_float(125829120)));
                            unsigned int _min_346 = ((s_24) < (260046848) ? (s_24) : (260046848));
                            unsigned int h_25 = _min_346 + ((h_noise[12] & 536805376) >> 16) >> 13;
                            unsigned int mag_24 = ((s_24 <= 2139095040) ? h_25 : 32256);
                            uint32_t mags_11;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_11) : "r"(mag_23), "r"(mag_24));
                            uint32_t signs_11;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_11) : "r"(__as_u32(S[20])), "r"(__as_u32(S[21])));
                            unsigned int word_41 = signs_11 & 2147516416u | mags_11;
                            h_words[0] = word_41;
                            float _abs_347;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_347) : "f"(S[22]));
                            unsigned int s_25 = __as_u32(mul_f32_rz_noftz(_abs_347, __uint_as_float(125829120)));
                            unsigned int _min_348 = ((s_25) < (260046848) ? (s_25) : (260046848));
                            unsigned int h_26 = _min_348 + (h_noise[13] & 8191) >> 13;
                            unsigned int mag_25 = ((s_25 <= 2139095040) ? h_26 : 32256);
                            float _abs_349;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_349) : "f"(S[23]));
                            unsigned int s_26 = __as_u32(mul_f32_rz_noftz(_abs_349, __uint_as_float(125829120)));
                            unsigned int _min_350 = ((s_26) < (260046848) ? (s_26) : (260046848));
                            unsigned int h_27 = _min_350 + ((h_noise[13] & 536805376) >> 16) >> 13;
                            unsigned int mag_26 = ((s_26 <= 2139095040) ? h_27 : 32256);
                            uint32_t mags_12;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_12) : "r"(mag_25), "r"(mag_26));
                            uint32_t signs_12;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_12) : "r"(__as_u32(S[22])), "r"(__as_u32(S[23])));
                            unsigned int word_42 = signs_12 & 2147516416u | mags_12;
                            h_words[1] = word_42;
                            reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                            float _abs_351;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_351) : "f"(S[28]));
                            unsigned int s_27 = __as_u32(mul_f32_rz_noftz(_abs_351, __uint_as_float(125829120)));
                            unsigned int _min_352 = ((s_27) < (260046848) ? (s_27) : (260046848));
                            unsigned int h_28 = _min_352 + (h_noise[14] & 8191) >> 13;
                            unsigned int mag_27 = ((s_27 <= 2139095040) ? h_28 : 32256);
                            float _abs_353;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_353) : "f"(S[29]));
                            unsigned int s_28 = __as_u32(mul_f32_rz_noftz(_abs_353, __uint_as_float(125829120)));
                            unsigned int _min_354 = ((s_28) < (260046848) ? (s_28) : (260046848));
                            unsigned int h_29 = _min_354 + ((h_noise[14] & 536805376) >> 16) >> 13;
                            unsigned int mag_28 = ((s_28 <= 2139095040) ? h_29 : 32256);
                            uint32_t mags_13;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_13) : "r"(mag_27), "r"(mag_28));
                            uint32_t signs_13;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_13) : "r"(__as_u32(S[28])), "r"(__as_u32(S[29])));
                            unsigned int word_43 = signs_13 & 2147516416u | mags_13;
                            h_words[0] = word_43;
                            float _abs_355;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_355) : "f"(S[30]));
                            unsigned int s_29 = __as_u32(mul_f32_rz_noftz(_abs_355, __uint_as_float(125829120)));
                            unsigned int _min_356 = ((s_29) < (260046848) ? (s_29) : (260046848));
                            unsigned int h_30 = _min_356 + (h_noise[15] & 8191) >> 13;
                            unsigned int mag_29 = ((s_29 <= 2139095040) ? h_30 : 32256);
                            float _abs_357;
                            asm("abs.f32 %0, %1;" : "=f"(_abs_357) : "f"(S[31]));
                            unsigned int s_30 = __as_u32(mul_f32_rz_noftz(_abs_357, __uint_as_float(125829120)));
                            unsigned int _min_358 = ((s_30) < (260046848) ? (s_30) : (260046848));
                            unsigned int h_31 = _min_358 + ((h_noise[15] & 536805376) >> 16) >> 13;
                            unsigned int mag_30 = ((s_30 <= 2139095040) ? h_31 : 32256);
                            uint32_t mags_14;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(mags_14) : "r"(mag_29), "r"(mag_30));
                            uint32_t signs_14;
                            asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(signs_14) : "r"(__as_u32(S[30])), "r"(__as_u32(S[31])));
                            unsigned int word_44 = signs_14 & 2147516416u | mags_14;
                            h_words[1] = word_44;
                            reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                        }
                    }
                    if (philox_rounds == 0) {
                        uint32_t _cvt_rn_f16x2_f32_359;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_359) : "f"(S[1]), "f"(S[0]));
                        h_words[0] = _cvt_rn_f16x2_f32_359;
                        uint32_t _cvt_rn_f16x2_f32_360;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_360) : "f"(S[3]), "f"(S[2]));
                        h_words[1] = _cvt_rn_f16x2_f32_360;
                        reinterpret_cast<int2*>(state + (write_rows_base))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_361;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_361) : "f"(S[5]), "f"(S[4]));
                        h_words[0] = _cvt_rn_f16x2_f32_361;
                        uint32_t _cvt_rn_f16x2_f32_362;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_362) : "f"(S[7]), "f"(S[6]));
                        h_words[1] = _cvt_rn_f16x2_f32_362;
                        reinterpret_cast<int2*>(state + (write_rows_base + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_363;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_363) : "f"(S[9]), "f"(S[8]));
                        h_words[0] = _cvt_rn_f16x2_f32_363;
                        uint32_t _cvt_rn_f16x2_f32_364;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_364) : "f"(S[11]), "f"(S[10]));
                        h_words[1] = _cvt_rn_f16x2_f32_364;
                        reinterpret_cast<int2*>(state + (write_rows_base + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_365;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_365) : "f"(S[13]), "f"(S[12]));
                        h_words[0] = _cvt_rn_f16x2_f32_365;
                        uint32_t _cvt_rn_f16x2_f32_366;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_366) : "f"(S[15]), "f"(S[14]));
                        h_words[1] = _cvt_rn_f16x2_f32_366;
                        reinterpret_cast<int2*>(state + (write_rows_base + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_367;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_367) : "f"(S[17]), "f"(S[16]));
                        h_words[0] = _cvt_rn_f16x2_f32_367;
                        uint32_t _cvt_rn_f16x2_f32_368;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_368) : "f"(S[19]), "f"(S[18]));
                        h_words[1] = _cvt_rn_f16x2_f32_368;
                        reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_369;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_369) : "f"(S[21]), "f"(S[20]));
                        h_words[0] = _cvt_rn_f16x2_f32_369;
                        uint32_t _cvt_rn_f16x2_f32_370;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_370) : "f"(S[23]), "f"(S[22]));
                        h_words[1] = _cvt_rn_f16x2_f32_370;
                        reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 32ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_371;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_371) : "f"(S[25]), "f"(S[24]));
                        h_words[0] = _cvt_rn_f16x2_f32_371;
                        uint32_t _cvt_rn_f16x2_f32_372;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_372) : "f"(S[27]), "f"(S[26]));
                        h_words[1] = _cvt_rn_f16x2_f32_372;
                        reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 64ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                        uint32_t _cvt_rn_f16x2_f32_373;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_373) : "f"(S[29]), "f"(S[28]));
                        h_words[0] = _cvt_rn_f16x2_f32_373;
                        uint32_t _cvt_rn_f16x2_f32_374;
                        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_374) : "f"(S[31]), "f"(S[30]));
                        h_words[1] = _cvt_rn_f16x2_f32_374;
                        reinterpret_cast<int2*>(state + (write_rows_base + state_stride_p2 + 96ll))[0] = reinterpret_cast<int2*>(h_words)[0];
                    }
                }
            }
        }
    }
}

} // extern "C"
