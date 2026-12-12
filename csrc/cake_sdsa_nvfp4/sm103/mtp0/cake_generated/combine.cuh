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
#define THREADS 64

#include <math_constants.h>

__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}

extern "C" {

__global__ __launch_bounds__(64) void
kernel_kf_mtp0_cake_combine(__nv_bfloat16* __restrict__ part_o, float* __restrict__ part_ml, __nv_bfloat16* __restrict__ out, int num_splits, float out_scale, float* __restrict__ lse)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    int row = blockIdx.x / 16;
    int h = blockIdx.x % 16 * 2 + warp;
    int l = lane;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float m_s = -CUDART_INF_F;
    float l_s = 0.0f;
    if (l < num_splits) {
        long long u = (long long)(row * num_splits + l) * 64;
        m_s = part_ml[u + (long long)h];
        l_s = part_ml[u + (long long)(32 + h)];
    }
    float mx = m_s;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        mx = max_noftz(mx, __shfl_xor_sync(0xFFFFFFFF, mx, offset));
    float mref = ((mx == -CUDART_INF_F) ? 0.0f : mx);
    float wgt = approx_exp2(m_s - mref);
    float lsum = wgt * l_s;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        lsum += __shfl_xor_sync(0xFFFFFFFF, lsum, offset);
    float acc[8] = {0};
    unsigned int raw[64];
    float val[8];
    long long base = (long long)(row * num_splits) * 8192 + (long long)(h * 256 + l * 8);
    if (0 < num_splits) {
        {
            uint4 _uv4_0 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 0)) + 0);
            raw[0 + 0] = _uv4_0.x;
            raw[0 + 1] = _uv4_0.y;
            raw[0 + 2] = _uv4_0.z;
            raw[0 + 3] = _uv4_0.w;
        }
    }
    if (1 < num_splits) {
        {
            uint4 _uv4_1 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 8192)) + 0);
            raw[4 + 0] = _uv4_1.x;
            raw[4 + 1] = _uv4_1.y;
            raw[4 + 2] = _uv4_1.z;
            raw[4 + 3] = _uv4_1.w;
        }
    }
    if (2 < num_splits) {
        {
            uint4 _uv4_2 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 16384)) + 0);
            raw[8 + 0] = _uv4_2.x;
            raw[8 + 1] = _uv4_2.y;
            raw[8 + 2] = _uv4_2.z;
            raw[8 + 3] = _uv4_2.w;
        }
    }
    if (3 < num_splits) {
        {
            uint4 _uv4_3 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 24576)) + 0);
            raw[12 + 0] = _uv4_3.x;
            raw[12 + 1] = _uv4_3.y;
            raw[12 + 2] = _uv4_3.z;
            raw[12 + 3] = _uv4_3.w;
        }
    }
    if (4 < num_splits) {
        {
            uint4 _uv4_4 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 32768)) + 0);
            raw[16 + 0] = _uv4_4.x;
            raw[16 + 1] = _uv4_4.y;
            raw[16 + 2] = _uv4_4.z;
            raw[16 + 3] = _uv4_4.w;
        }
    }
    if (5 < num_splits) {
        {
            uint4 _uv4_5 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 40960)) + 0);
            raw[20 + 0] = _uv4_5.x;
            raw[20 + 1] = _uv4_5.y;
            raw[20 + 2] = _uv4_5.z;
            raw[20 + 3] = _uv4_5.w;
        }
    }
    if (6 < num_splits) {
        {
            uint4 _uv4_6 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 49152)) + 0);
            raw[24 + 0] = _uv4_6.x;
            raw[24 + 1] = _uv4_6.y;
            raw[24 + 2] = _uv4_6.z;
            raw[24 + 3] = _uv4_6.w;
        }
    }
    if (7 < num_splits) {
        {
            uint4 _uv4_7 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 57344)) + 0);
            raw[28 + 0] = _uv4_7.x;
            raw[28 + 1] = _uv4_7.y;
            raw[28 + 2] = _uv4_7.z;
            raw[28 + 3] = _uv4_7.w;
        }
    }
    if (8 < num_splits) {
        {
            uint4 _uv4_8 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 65536)) + 0);
            raw[32 + 0] = _uv4_8.x;
            raw[32 + 1] = _uv4_8.y;
            raw[32 + 2] = _uv4_8.z;
            raw[32 + 3] = _uv4_8.w;
        }
    }
    if (9 < num_splits) {
        {
            uint4 _uv4_9 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 73728)) + 0);
            raw[36 + 0] = _uv4_9.x;
            raw[36 + 1] = _uv4_9.y;
            raw[36 + 2] = _uv4_9.z;
            raw[36 + 3] = _uv4_9.w;
        }
    }
    if (10 < num_splits) {
        {
            uint4 _uv4_10 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 81920)) + 0);
            raw[40 + 0] = _uv4_10.x;
            raw[40 + 1] = _uv4_10.y;
            raw[40 + 2] = _uv4_10.z;
            raw[40 + 3] = _uv4_10.w;
        }
    }
    if (11 < num_splits) {
        {
            uint4 _uv4_11 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 90112)) + 0);
            raw[44 + 0] = _uv4_11.x;
            raw[44 + 1] = _uv4_11.y;
            raw[44 + 2] = _uv4_11.z;
            raw[44 + 3] = _uv4_11.w;
        }
    }
    if (12 < num_splits) {
        {
            uint4 _uv4_12 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 98304)) + 0);
            raw[48 + 0] = _uv4_12.x;
            raw[48 + 1] = _uv4_12.y;
            raw[48 + 2] = _uv4_12.z;
            raw[48 + 3] = _uv4_12.w;
        }
    }
    if (13 < num_splits) {
        {
            uint4 _uv4_13 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 106496)) + 0);
            raw[52 + 0] = _uv4_13.x;
            raw[52 + 1] = _uv4_13.y;
            raw[52 + 2] = _uv4_13.z;
            raw[52 + 3] = _uv4_13.w;
        }
    }
    if (14 < num_splits) {
        {
            uint4 _uv4_14 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 114688)) + 0);
            raw[56 + 0] = _uv4_14.x;
            raw[56 + 1] = _uv4_14.y;
            raw[56 + 2] = _uv4_14.z;
            raw[56 + 3] = _uv4_14.w;
        }
    }
    if (15 < num_splits) {
        {
            uint4 _uv4_15 = *reinterpret_cast<const uint4*>(reinterpret_cast<unsigned int*>(part_o + (base + 122880)) + 0);
            raw[60 + 0] = _uv4_15.x;
            raw[60 + 1] = _uv4_15.y;
            raw[60 + 2] = _uv4_15.z;
            raw[60 + 3] = _uv4_15.w;
        }
    }
    if (0 < num_splits) {
        float ws_0 = __shfl_sync(0xFFFFFFFF, wgt, 0);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[_pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[_pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_0 = 0; k_0 < 8; k_0++) {
            acc[k_0] = acc[k_0] + ws_0 * val[k_0];
        }
    }
    if (1 < num_splits) {
        float ws_1 = __shfl_sync(0xFFFFFFFF, wgt, 1);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[4 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[4 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_1 = 0; k_1 < 8; k_1++) {
            acc[k_1] = acc[k_1] + ws_1 * val[k_1];
        }
    }
    if (2 < num_splits) {
        float ws_2 = __shfl_sync(0xFFFFFFFF, wgt, 2);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[8 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[8 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_2 = 0; k_2 < 8; k_2++) {
            acc[k_2] = acc[k_2] + ws_2 * val[k_2];
        }
    }
    if (3 < num_splits) {
        float ws_3 = __shfl_sync(0xFFFFFFFF, wgt, 3);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[12 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[12 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_3 = 0; k_3 < 8; k_3++) {
            acc[k_3] = acc[k_3] + ws_3 * val[k_3];
        }
    }
    if (4 < num_splits) {
        float ws_4 = __shfl_sync(0xFFFFFFFF, wgt, 4);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[16 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[16 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_4 = 0; k_4 < 8; k_4++) {
            acc[k_4] = acc[k_4] + ws_4 * val[k_4];
        }
    }
    if (5 < num_splits) {
        float ws_5 = __shfl_sync(0xFFFFFFFF, wgt, 5);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[20 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[20 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_5 = 0; k_5 < 8; k_5++) {
            acc[k_5] = acc[k_5] + ws_5 * val[k_5];
        }
    }
    if (6 < num_splits) {
        float ws_6 = __shfl_sync(0xFFFFFFFF, wgt, 6);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[24 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[24 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_6 = 0; k_6 < 8; k_6++) {
            acc[k_6] = acc[k_6] + ws_6 * val[k_6];
        }
    }
    if (7 < num_splits) {
        float ws_7 = __shfl_sync(0xFFFFFFFF, wgt, 7);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[28 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[28 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_7 = 0; k_7 < 8; k_7++) {
            acc[k_7] = acc[k_7] + ws_7 * val[k_7];
        }
    }
    if (8 < num_splits) {
        float ws_8 = __shfl_sync(0xFFFFFFFF, wgt, 8);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[32 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[32 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_8 = 0; k_8 < 8; k_8++) {
            acc[k_8] = acc[k_8] + ws_8 * val[k_8];
        }
    }
    if (9 < num_splits) {
        float ws_9 = __shfl_sync(0xFFFFFFFF, wgt, 9);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[36 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[36 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_9 = 0; k_9 < 8; k_9++) {
            acc[k_9] = acc[k_9] + ws_9 * val[k_9];
        }
    }
    if (10 < num_splits) {
        float ws_10 = __shfl_sync(0xFFFFFFFF, wgt, 10);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[40 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[40 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_10 = 0; k_10 < 8; k_10++) {
            acc[k_10] = acc[k_10] + ws_10 * val[k_10];
        }
    }
    if (11 < num_splits) {
        float ws_11 = __shfl_sync(0xFFFFFFFF, wgt, 11);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[44 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[44 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_11 = 0; k_11 < 8; k_11++) {
            acc[k_11] = acc[k_11] + ws_11 * val[k_11];
        }
    }
    if (12 < num_splits) {
        float ws_12 = __shfl_sync(0xFFFFFFFF, wgt, 12);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[48 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[48 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_12 = 0; k_12 < 8; k_12++) {
            acc[k_12] = acc[k_12] + ws_12 * val[k_12];
        }
    }
    if (13 < num_splits) {
        float ws_13 = __shfl_sync(0xFFFFFFFF, wgt, 13);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[52 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[52 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_13 = 0; k_13 < 8; k_13++) {
            acc[k_13] = acc[k_13] + ws_13 * val[k_13];
        }
    }
    if (14 < num_splits) {
        float ws_14 = __shfl_sync(0xFFFFFFFF, wgt, 14);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[56 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[56 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_14 = 0; k_14 < 8; k_14++) {
            acc[k_14] = acc[k_14] + ws_14 * val[k_14];
        }
    }
    if (15 < num_splits) {
        float ws_15 = __shfl_sync(0xFFFFFFFF, wgt, 15);
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&val[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(raw[60 + _pair]) << 16);
            (&val[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(raw[60 + _pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int k_15 = 0; k_15 < 8; k_15++) {
            acc[k_15] = acc[k_15] + ws_15 * val[k_15];
        }
    }
    float inv = lsum > 0.0f ? out_scale / lsum : 0.0f;
    if (lse != nullptr && l == 0) lse[(long long)row * 32 + h] = (lsum > 0.0f) ? mref + __log2f(lsum) : -CUDART_INF_F;
    unsigned int ob[4];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        acc[k] = acc[k] * inv;
    }
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
        ob[_lp] = *(uint32_t*)&_bf2;
    }
    long long dst = (long long)row * 8192 + (long long)(h * 256 + l * 8);
    reinterpret_cast<int4*>(reinterpret_cast<unsigned int*>(out + dst))[0] = reinterpret_cast<int4*>(ob)[0];
}

} // extern "C"

