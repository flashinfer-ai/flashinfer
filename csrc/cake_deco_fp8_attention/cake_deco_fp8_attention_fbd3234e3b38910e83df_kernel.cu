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

#define LAUNCH_MIN_BLOCKS 2

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_fbd3234e3b38910e83df(__nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, float* __restrict__ partials, float* __restrict__ v_mean, int* __restrict__ cu_seqlens_kv, int seqlen_kv, int num_kv_heads, int num_tiles, int is_varlen, int k_stride_b, int k_stride_s, int k_stride_h, int v_stride_b, int v_stride_s, int v_stride_h)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
#if __CUDA_ARCH__ == 1000
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);
#else
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    float* red = reinterpret_cast<float*>(smem_raw + 0);
    const int red_addr = smem + 0;
    float* vm_smem = reinterpret_cast<float*>(smem_raw + 32768);
    const int vm_addr = smem + 32768;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int col = (tid & 15) * 8;
    int rgrp = tid >> 4;
    int tile = bid % num_tiles;
    int bh = bid / num_tiles;
    int batch = bh / num_kv_heads;
    int head = bh % num_kv_heads;
    int kv_start = ((is_varlen != 0) ? cu_seqlens_kv[batch] : 0);
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - kv_start : seqlen_kv);
    int row_begin = tile * 128;
    int row_end = ((row_begin + 128 < s_kv) ? row_begin + 128 : s_kv);
    int valid_rows = ((row_end > row_begin) ? row_end - row_begin : 1);
    int k_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + head * k_stride_h + col;
    int v_base = ((is_varlen != 0) ? kv_start * v_stride_s : batch * v_stride_b) + head * v_stride_h + col;
    alignas(8) float ksum[8];
    alignas(8) float vsum[8];
    alignas(8) float vmin[8];
    alignas(8) float vmax_raw[8];
    alignas(8) float vvals[64];
    for (int e = 0; e < 8; e++) {
        ksum[e] = 0.0f;
        vsum[e] = 0.0f;
        vmin[e] = CUDART_INF_F;
        vmax_raw[e] = -CUDART_INF_F;
    }
    for (int st = 0; st < 8; st++) {
        int row = row_begin + rgrp + st * 16;
        if (row < s_kv) {
            alignas(8) float kload[8];
            alignas(8) float vload[8];
            {
                const uint4* _vptr_0 = reinterpret_cast<const uint4*>(K + (k_base + row * k_stride_s) + 0);
                uint4 _vld_0[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_0[_blk] = _vptr_0[_blk];
                    uint32_t* _vpairs_0 = reinterpret_cast<uint32_t*>(&_vld_0[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&kload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_0[_pair]) << 16);
                        (&kload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_0[_pair]) & 0xffff0000u);
                    }
                }
            }
            {
                const uint4* _vptr_1 = reinterpret_cast<const uint4*>(V + (v_base + row * v_stride_s) + 0);
                uint4 _vld_1[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_1[_blk] = _vptr_1[_blk];
                    uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) << 16);
                        (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) & 0xffff0000u);
                    }
                }
            }
            for (int e_1 = 0; e_1 < 8; e_1++) {
                float vf = vload[e_1];
                ksum[e_1] = ksum[e_1] + kload[e_1];
                vsum[e_1] = vsum[e_1] + vf;
                vmin[e_1] = fminf(vmin[e_1], vf);
                vmax_raw[e_1] = fmaxf(vmax_raw[e_1], vf);
                vvals[st * 8 + e_1] = vf;
            }
        } else {
            for (int e_2 = 0; e_2 < 8; e_2++) {
                vvals[st * 8 + e_2] = 0.0f;
            }
        }
    }
    for (int e_3 = 0; e_3 < 8; e_3++) {
        red[rgrp * 128 + col + e_3] = ksum[e_3];
        red[(16 + rgrp) * 128 + col + e_3] = vsum[e_3];
        red[(32 + rgrp) * 128 + col + e_3] = vmin[e_3];
        red[(48 + rgrp) * 128 + col + e_3] = vmax_raw[e_3];
    }
    __syncthreads();
    int p_out = bid * 640;
    if (tid < 128) {
        int c0 = tid;
        float total_k = 0.0f;
        float mn_v = CUDART_INF_F;
        float mx_v = -CUDART_INF_F;
        for (int g = 0; g < 16; g++) {
            total_k = total_k + red[g * 128 + c0];
            mn_v = fminf(mn_v, red[(32 + g) * 128 + c0]);
            mx_v = fmaxf(mx_v, red[(48 + g) * 128 + c0]);
        }
        *(reinterpret_cast<float*>(partials + (p_out + c0)) + (0)) = total_k;
        *(reinterpret_cast<float*>(partials + (p_out + 384 + c0)) + (0)) = mn_v;
        *(reinterpret_cast<float*>(partials + (p_out + 512 + c0)) + (0)) = mx_v;
    } else if (tid < 256) {
        int c1 = tid - 128;
        float total_v = 0.0f;
        for (int g_1 = 0; g_1 < 16; g_1++) {
            total_v = total_v + red[(16 + g_1) * 128 + c1];
        }
        float vm = __fdiv_rn(total_v, (float)valid_rows);
        vm_smem[c1] = vm;
        *(reinterpret_cast<float*>(v_mean + (bid * 128 + c1)) + (0)) = vm;
        *(reinterpret_cast<float*>(partials + (p_out + 256 + c1)) + (0)) = total_v;
    }
    __syncthreads();
    alignas(8) float vm_reg[8];
    alignas(8) float vmax[8];
    for (int e_4 = 0; e_4 < 8; e_4++) {
        vm_reg[e_4] = vm_smem[col + e_4];
        vmax[e_4] = 0.0f;
    }
    for (int st_1 = 0; st_1 < 8; st_1++) {
        int row_1 = row_begin + rgrp + st_1 * 16;
        if (row_1 < s_kv) {
            for (int e_5 = 0; e_5 < 8; e_5++) {
                vmax[e_5] = fmaxf(vmax[e_5], fabsf(vvals[st_1 * 8 + e_5] - vm_reg[e_5]));
            }
        }
    }
    for (int e_6 = 0; e_6 < 8; e_6++) {
        red[rgrp * 128 + col + e_6] = vmax[e_6];
    }
    __syncthreads();
    if (tid < 128) {
        float vmx = 0.0f;
        for (int g_2 = 0; g_2 < 16; g_2++) {
            vmx = fmaxf(vmx, red[g_2 * 128 + tid]);
        }
        *(reinterpret_cast<float*>(partials + (p_out + 128 + tid)) + (0)) = vmx;
    }
}

} // extern "C"
