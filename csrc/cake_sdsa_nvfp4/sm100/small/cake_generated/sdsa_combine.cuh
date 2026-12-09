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
#if defined(__CUDACC_RTC__)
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

#define CAKE_INF CUDART_INF_F
#define THREADS 128

#include <math_constants.h>

__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

extern "C" {

__global__ __launch_bounds__(128) void
kernel_kf_small_cake_sdsa_combine(int nsplit, float scale, float* ws, unsigned int* out)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    int blk = blockIdx.x;
    int lane_1 = lane;
    int w = warp;
    int r = blk >> 5;
    int h = blk & 31;
    int d0 = w * 64 + lane_1 * 2;
    long long base = (long long)r * (long long)nsplit * 8256;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float gm = -CUDART_INF_F;
    float gl = 0.0f;
    float acc[2];
    #pragma unroll
    for (int e = 0; e < 2; e++) {
        acc[e] = 0.0f;
    }
    float pw[16];
    float pm[8];
    float pl[8];
    for (int s0 = 0; s0 < nsplit; s0 += 8) {
        int su_0 = s0;
        pm[0] = -CUDART_INF_F;
        pl[0] = 0.0f;
        pw[0] = 0.0f;
        pw[1] = 0.0f;
        if (su_0 < nsplit) {
            long long sb_0 = base + (long long)su_0 * 8256;
            {
                float2 _v2_0 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_0 + (long long)(h * 256 + d0))) + 0);
                pw[0] = _v2_0.x;
                pw[0 + 1] = _v2_0.y;
            }
            pm[0] = ws[sb_0 + (long long)(8192 + h)];
            pl[0] = ws[sb_0 + (long long)(8224 + h)];
        }
        int su_1 = s0 + 1;
        pm[1] = -CUDART_INF_F;
        pl[1] = 0.0f;
        pw[2] = 0.0f;
        pw[3] = 0.0f;
        if (su_1 < nsplit) {
            long long sb_1 = base + (long long)su_1 * 8256;
            {
                float2 _v2_1 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_1 + (long long)(h * 256 + d0))) + 0);
                pw[2] = _v2_1.x;
                pw[2 + 1] = _v2_1.y;
            }
            pm[1] = ws[sb_1 + (long long)(8192 + h)];
            pl[1] = ws[sb_1 + (long long)(8224 + h)];
        }
        int su_2 = s0 + 2;
        pm[2] = -CUDART_INF_F;
        pl[2] = 0.0f;
        pw[4] = 0.0f;
        pw[5] = 0.0f;
        if (su_2 < nsplit) {
            long long sb_2 = base + (long long)su_2 * 8256;
            {
                float2 _v2_2 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_2 + (long long)(h * 256 + d0))) + 0);
                pw[4] = _v2_2.x;
                pw[4 + 1] = _v2_2.y;
            }
            pm[2] = ws[sb_2 + (long long)(8192 + h)];
            pl[2] = ws[sb_2 + (long long)(8224 + h)];
        }
        int su_3 = s0 + 3;
        pm[3] = -CUDART_INF_F;
        pl[3] = 0.0f;
        pw[6] = 0.0f;
        pw[7] = 0.0f;
        if (su_3 < nsplit) {
            long long sb_3 = base + (long long)su_3 * 8256;
            {
                float2 _v2_3 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_3 + (long long)(h * 256 + d0))) + 0);
                pw[6] = _v2_3.x;
                pw[6 + 1] = _v2_3.y;
            }
            pm[3] = ws[sb_3 + (long long)(8192 + h)];
            pl[3] = ws[sb_3 + (long long)(8224 + h)];
        }
        int su_4 = s0 + 4;
        pm[4] = -CUDART_INF_F;
        pl[4] = 0.0f;
        pw[8] = 0.0f;
        pw[9] = 0.0f;
        if (su_4 < nsplit) {
            long long sb_4 = base + (long long)su_4 * 8256;
            {
                float2 _v2_4 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_4 + (long long)(h * 256 + d0))) + 0);
                pw[8] = _v2_4.x;
                pw[8 + 1] = _v2_4.y;
            }
            pm[4] = ws[sb_4 + (long long)(8192 + h)];
            pl[4] = ws[sb_4 + (long long)(8224 + h)];
        }
        int su_5 = s0 + 5;
        pm[5] = -CUDART_INF_F;
        pl[5] = 0.0f;
        pw[10] = 0.0f;
        pw[11] = 0.0f;
        if (su_5 < nsplit) {
            long long sb_5 = base + (long long)su_5 * 8256;
            {
                float2 _v2_5 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_5 + (long long)(h * 256 + d0))) + 0);
                pw[10] = _v2_5.x;
                pw[10 + 1] = _v2_5.y;
            }
            pm[5] = ws[sb_5 + (long long)(8192 + h)];
            pl[5] = ws[sb_5 + (long long)(8224 + h)];
        }
        int su_6 = s0 + 6;
        pm[6] = -CUDART_INF_F;
        pl[6] = 0.0f;
        pw[12] = 0.0f;
        pw[13] = 0.0f;
        if (su_6 < nsplit) {
            long long sb_6 = base + (long long)su_6 * 8256;
            {
                float2 _v2_6 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_6 + (long long)(h * 256 + d0))) + 0);
                pw[12] = _v2_6.x;
                pw[12 + 1] = _v2_6.y;
            }
            pm[6] = ws[sb_6 + (long long)(8192 + h)];
            pl[6] = ws[sb_6 + (long long)(8224 + h)];
        }
        int su_7 = s0 + 7;
        pm[7] = -CUDART_INF_F;
        pl[7] = 0.0f;
        pw[14] = 0.0f;
        pw[15] = 0.0f;
        if (su_7 < nsplit) {
            long long sb_7 = base + (long long)su_7 * 8256;
            {
                float2 _v2_7 = *reinterpret_cast<const float2*>(reinterpret_cast<float*>(ws + (sb_7 + (long long)(h * 256 + d0))) + 0);
                pw[14] = _v2_7.x;
                pw[14 + 1] = _v2_7.y;
            }
            pm[7] = ws[sb_7 + (long long)(8192 + h)];
            pl[7] = ws[sb_7 + (long long)(8224 + h)];
        }
        float bm = gm;
        bm = fmaxf(bm, pm[0]);
        bm = fmaxf(bm, pm[1]);
        bm = fmaxf(bm, pm[2]);
        bm = fmaxf(bm, pm[3]);
        bm = fmaxf(bm, pm[4]);
        bm = fmaxf(bm, pm[5]);
        bm = fmaxf(bm, pm[6]);
        bm = fmaxf(bm, pm[7]);
        if (bm != -CUDART_INF_F) {
            float fo = approx_exp2(gm - bm);
            gl = gl * fo;
            acc[0] = acc[0] * fo;
            acc[1] = acc[1] * fo;
            float fn_0 = approx_exp2(pm[0] - bm);
            gl = gl + pl[0] * fn_0;
            acc[0] = acc[0] + pw[0] * fn_0;
            acc[1] = acc[1] + pw[1] * fn_0;
            float fn_1 = approx_exp2(pm[1] - bm);
            gl = gl + pl[1] * fn_1;
            acc[0] = acc[0] + pw[2] * fn_1;
            acc[1] = acc[1] + pw[3] * fn_1;
            float fn_2 = approx_exp2(pm[2] - bm);
            gl = gl + pl[2] * fn_2;
            acc[0] = acc[0] + pw[4] * fn_2;
            acc[1] = acc[1] + pw[5] * fn_2;
            float fn_3 = approx_exp2(pm[3] - bm);
            gl = gl + pl[3] * fn_3;
            acc[0] = acc[0] + pw[6] * fn_3;
            acc[1] = acc[1] + pw[7] * fn_3;
            float fn_4 = approx_exp2(pm[4] - bm);
            gl = gl + pl[4] * fn_4;
            acc[0] = acc[0] + pw[8] * fn_4;
            acc[1] = acc[1] + pw[9] * fn_4;
            float fn_5 = approx_exp2(pm[5] - bm);
            gl = gl + pl[5] * fn_5;
            acc[0] = acc[0] + pw[10] * fn_5;
            acc[1] = acc[1] + pw[11] * fn_5;
            float fn_6 = approx_exp2(pm[6] - bm);
            gl = gl + pl[6] * fn_6;
            acc[0] = acc[0] + pw[12] * fn_6;
            acc[1] = acc[1] + pw[13] * fn_6;
            float fn_7 = approx_exp2(pm[7] - bm);
            gl = gl + pl[7] * fn_7;
            acc[0] = acc[0] + pw[14] * fn_7;
            acc[1] = acc[1] + pw[15] * fn_7;
            gm = bm;
        }
    }
    float f = scale / gl;
    #pragma unroll
    for (int e_1 = 0; e_1 < 2; e_1++) {
        acc[e_1] = acc[e_1] * f;
    }
    unsigned int obw[1];
    #pragma unroll
    for (int _lp = 0; _lp < 1; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
        obw[_lp] = *(uint32_t*)&_bf2;
    }
    out[(long long)(r * 32 + h) * 128 + (long long)(d0 / 2)] = obw[0];
}

} // extern "C"

