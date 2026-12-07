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

extern "C" {

__global__ __launch_bounds__(128, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_978c5216ecc290c87656(float* __restrict__ partials, float* __restrict__ mean_k, float* __restrict__ v_scale_blk, float* __restrict__ v_mean_head, float* __restrict__ v_scale_head, int* __restrict__ cu_seqlens_kv, int seqlen_kv, int num_kv_heads, int num_tiles, int is_varlen)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int c = tid;
    int batch = bid / num_kv_heads;
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - cu_seqlens_kv[batch] : seqlen_kv);
    int live_tiles = ((s_kv > 0) ? (s_kv + 127) / 128 : 0);
    int base = bid * num_tiles * 640 + c;
    float k_sum = 0.0f;
    float v_blk_max = 0.0f;
    float v_sum = 0.0f;
    float v_mn = CUDART_INF_F;
    float v_mx = -CUDART_INF_F;
    #pragma unroll 8
    for (int tile = 0; tile < live_tiles; tile++) {
        int off = base + tile * 640;
        k_sum = k_sum + partials[off];
        v_blk_max = fmaxf(v_blk_max, partials[off + 128]);
        v_sum = v_sum + partials[off + 256];
        v_mn = fminf(v_mn, partials[off + 384]);
        v_mx = fmaxf(v_mx, partials[off + 512]);
    }
    int out = bid * 128 + c;
    if (s_kv > 0) {
        float inv_s = __fdiv_rn(1.0f, (float)s_kv);
        float vm_h = v_sum * inv_s;
        float vh_amax = fmaxf(fmaxf(v_mx - vm_h, vm_h - v_mn), 1e-12f);
        *(reinterpret_cast<float*>(mean_k + out) + (0)) = k_sum * inv_s;
        float _fdiv_0 = __fdiv_rn(fmaxf(v_blk_max, 1e-12f), 448.0f);
        *(reinterpret_cast<float*>(v_scale_blk + out) + (0)) = _fdiv_0;
        *(reinterpret_cast<float*>(v_mean_head + out) + (0)) = vm_h;
        float _fdiv_1 = __fdiv_rn(vh_amax, 448.0f);
        *(reinterpret_cast<float*>(v_scale_head + out) + (0)) = _fdiv_1;
    } else {
        *(reinterpret_cast<float*>(mean_k + out) + (0)) = 0.0f;
        *(reinterpret_cast<float*>(v_scale_blk + out) + (0)) = 1.0f;
        *(reinterpret_cast<float*>(v_mean_head + out) + (0)) = 0.0f;
        *(reinterpret_cast<float*>(v_scale_head + out) + (0)) = 1.0f;
    }
}

} // extern "C"
