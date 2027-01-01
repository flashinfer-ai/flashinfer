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
#define THREADS 256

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

__global__ __launch_bounds__(256) void
kernel_kf_large_cake_combine(unsigned int* __restrict__ ws_o, float* __restrict__ ws_lse, unsigned int* __restrict__ out, int num_rows, int splits, float out_scale)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    int r = blockIdx.x;
    int h = blockIdx.y * 8 + (tid >> 5);
    int d0 = 8 * lane;
    int hr = r * 32 + h;
    float lmax = -CUDART_INF_F;
    #pragma unroll 8
    for (int s = 0; s < splits; s++) {
        lmax = max_noftz(lmax, ws_lse[s * num_rows * 32 + hr]);
    }
    float acc[8] = {0};
    float part[8];
    unsigned int pw[4];
    float wsum = 0.0f;
    #pragma unroll 8
    for (int s_1 = 0; s_1 < splits; s_1++) {
        float ls = ws_lse[s_1 * num_rows * 32 + hr];
        float _exp2_0 = approx_exp2(ls - lmax);
        float wgt = ((ls == -CUDART_INF_F) ? 0.0f : _exp2_0);
        wsum = wsum + wgt;
        {
            uint4 _uv4_1 = *reinterpret_cast<const uint4*>(ws_o + (s_1 * num_rows * 32 + hr) * 128 + 4 * lane);
            pw[0 + 0] = _uv4_1.x;
            pw[0 + 1] = _uv4_1.y;
            pw[0 + 2] = _uv4_1.z;
            pw[0 + 3] = _uv4_1.w;
        }
        #pragma unroll
        for (int _pair = 0; _pair < 4; _pair++) {
            (&part[_pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(pw[_pair]) << 16);
            (&part[_pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(pw[_pair]) & 0xffff0000u);
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            acc[j] = __fmaf_rn(part[j], wgt, acc[j]);
        }
    }
    float scl = ((wsum == 0.0f) ? 0.0f : out_scale / wsum);
    #pragma unroll
    for (int j_1 = 0; j_1 < 8; j_1++) {
        acc[j_1] = acc[j_1] * scl;
    }
    unsigned int packed[4];
    #pragma unroll
    for (int _lp = 0; _lp < 4; _lp++) {
        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc[_lp*2 + 0], acc[_lp*2+1 + 0]));
        packed[_lp] = *(uint32_t*)&_bf2;
    }
    reinterpret_cast<int4*>(out + (hr * 128 + 4 * lane))[0] = reinterpret_cast<int4*>(packed)[0];
}

} // extern "C"

