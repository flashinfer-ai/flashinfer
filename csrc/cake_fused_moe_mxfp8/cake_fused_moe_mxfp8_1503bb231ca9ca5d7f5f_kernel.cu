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

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cake_fused_moe_mxfp8_1503bb231ca9ca5d7f5f(__nv_bfloat16* __restrict__ in_ptr, __nv_bfloat16* __restrict__ expert_weights, __nv_bfloat16* __restrict__ out_ptr, int* __restrict__ expanded_idx_to_permuted_idx, int hidden_dim, int hidden_dim_padded, int num_tokens, int top_k)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    __shared__ __align__(16) unsigned char smem_static_raw[384];

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    unsigned int* scale_smem = reinterpret_cast<unsigned int*>(smem_static_raw + 0);
    const int scale_smem_addr = (int)(unsigned long long)__cvta_generic_to_shared(scale_smem);
    int* idx_smem = reinterpret_cast<int*>(smem_static_raw + 128);
    const int idx_smem_addr = (int)(unsigned long long)__cvta_generic_to_shared(idx_smem);

    // === Task calls (declaration order) ===
    long long token_idx = (long long)bid;
    long long num_elems_in_padded_col = (long long)hidden_dim_padded / 8ll;
    long long num_elems_in_col = (long long)hidden_dim / 8ll;
    int num_chunks = top_k / 4;
    long long stream_bytes = (long long)num_tokens;
    stream_bytes = stream_bytes * (long long)top_k;
    stream_bytes = stream_bytes * (long long)hidden_dim_padded;
    stream_bytes = stream_bytes * 2ll;
    for (int k_chunk = tid; k_chunk < num_chunks; k_chunk += blockDim.x) {
        int expanded_idx = (int)(token_idx * (long long)top_k) + k_chunk * 4;
        alignas(8) int _vec_load_0[4];
        {
            const int4* _ivptr_0 = reinterpret_cast<const int4*>(expanded_idx_to_permuted_idx + expanded_idx + 0);
            int4 _ivld_0;
            _ivld_0 = *_ivptr_0;
            _vec_load_0[0 + 0] = _ivld_0.x;
            _vec_load_0[0 + 1] = _ivld_0.y;
            _vec_load_0[0 + 2] = _ivld_0.z;
            _vec_load_0[0 + 3] = _ivld_0.w;
        }
        alignas(8) unsigned int _vec_load_1[2];
        {
            const uint2* _ivptr_1 = reinterpret_cast<const uint2*>(expert_weights + expanded_idx + 0);
            uint2 _ivld_1;
            _ivld_1 = *_ivptr_1;
            _vec_load_1[0 + 0] = _ivld_1.x;
            _vec_load_1[0 + 1] = _ivld_1.y;
        }
        scale_smem[k_chunk * 2] = _vec_load_1[0];
        scale_smem[k_chunk * 2 + 1] = _vec_load_1[1];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            idx_smem[k_chunk * 4 + i] = _vec_load_0[i];
        }
    }
    long long offset = token_idx * (long long)hidden_dim;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    if (stream_bytes >= 67108864ll) {
        for (int elem_index = tid; elem_index < num_elems_in_col; elem_index += 256) {
            alignas(8) float thread_output[8] = {0};
            for (int k_chunk_1 = 0; k_chunk_1 < num_chunks; k_chunk_1++) {
                alignas(8) int permuted[4];
                #pragma unroll
                for (int ki = 0; ki < 4; ki++) {
                    permuted[ki] = idx_smem[k_chunk_1 * 4 + ki];
                }
                alignas(8) float input_elems[32];
                #pragma unroll
                for (int ki_1 = 0; ki_1 < 4; ki_1++) {
                    if (permuted[ki_1] != -1) {
                        long long elem = (long long)permuted[ki_1] * num_elems_in_padded_col + (long long)elem_index;
                        alignas(8) unsigned int vec[4];
                        {
                            uint32_t _uv4_2_0;
                            uint32_t _uv4_2_1;
                            uint32_t _uv4_2_2;
                            uint32_t _uv4_2_3;
                            asm volatile("ld.global.nc.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
                                : "=r"(_uv4_2_0), "=r"(_uv4_2_1), "=r"(_uv4_2_2), "=r"(_uv4_2_3) : "l"((const void*)(in_ptr + elem * 8ll + (0))) : "memory");
                            vec[0 + 0] = _uv4_2_0;
                            vec[0 + 1] = _uv4_2_1;
                            vec[0 + 2] = _uv4_2_2;
                            vec[0 + 3] = _uv4_2_3;
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems[ki_1 * 8 + _pair * 2])[0]), "=f"((&input_elems[ki_1 * 8 + _pair * 2])[1])
                                : "r"(vec[_pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems[ki_1 * 8 + 2 + _pair * 2])[0]), "=f"((&input_elems[ki_1 * 8 + 2 + _pair * 2])[1])
                                : "r"(vec[1 + _pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems[ki_1 * 8 + 4 + _pair * 2])[0]), "=f"((&input_elems[ki_1 * 8 + 4 + _pair * 2])[1])
                                : "r"(vec[2 + _pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems[ki_1 * 8 + 6 + _pair * 2])[0]), "=f"((&input_elems[ki_1 * 8 + 6 + _pair * 2])[1])
                                : "r"(vec[3 + _pair]));
                        }
                    }
                }
                alignas(8) float scale_f32[4];
                unsigned int word0 = scale_smem[k_chunk_1 * 2];
                unsigned int word1 = scale_smem[k_chunk_1 * 2 + 1];
                float _cvt_f32_bf16_3;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_3) : "h"((uint16_t)(word0 & 65535)));
                scale_f32[0] = _cvt_f32_bf16_3;
                float _cvt_f32_bf16_4;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_4) : "h"((uint16_t)(word0 >> 16)));
                scale_f32[1] = _cvt_f32_bf16_4;
                float _cvt_f32_bf16_5;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_5) : "h"((uint16_t)(word1 & 65535)));
                scale_f32[2] = _cvt_f32_bf16_5;
                float _cvt_f32_bf16_6;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_6) : "h"((uint16_t)(word1 >> 16)));
                scale_f32[3] = _cvt_f32_bf16_6;
                #pragma unroll
                for (int ki_2 = 0; ki_2 < 4; ki_2++) {
                    if (permuted[ki_2] != -1) {
                        #pragma unroll
                        for (int j = 0; j < 8; j++) {
                            float _fma_7;
                            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_7) : "f"(scale_f32[ki_2]), "f"(input_elems[ki_2 * 8 + j]), "f"(thread_output[j]));
                            thread_output[j] = _fma_7;
                        }
                    }
                }
            }
            alignas(8) unsigned int packed[4];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output[_lp*2 + 0], thread_output[_lp*2+1 + 0]));
                packed[_lp] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output[_lp*2 + 2], thread_output[_lp*2+1 + 2]));
                packed[_lp + 1] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output[_lp*2 + 4], thread_output[_lp*2+1 + 4]));
                packed[_lp + 2] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output[_lp*2 + 6], thread_output[_lp*2+1 + 6]));
                packed[_lp + 3] = *(uint32_t*)&_bf2;
            }
            asm volatile("st.global.L1::no_allocate.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(out_ptr + (offset + (long long)elem_index * 8ll)), "r"(packed[(0) + 0]), "r"(packed[(0) + 1]), "r"(packed[(0) + 2]), "r"(packed[(0) + 3]) : "memory");
        }
    } else {
        for (int elem_index_1 = tid; elem_index_1 < num_elems_in_col; elem_index_1 += 256) {
            alignas(8) float thread_output_1[8] = {0};
            for (int k_chunk_2 = 0; k_chunk_2 < num_chunks; k_chunk_2++) {
                alignas(8) int permuted_1[4];
                #pragma unroll
                for (int ki_3 = 0; ki_3 < 4; ki_3++) {
                    permuted_1[ki_3] = idx_smem[k_chunk_2 * 4 + ki_3];
                }
                alignas(8) float input_elems_1[32];
                #pragma unroll
                for (int ki_4 = 0; ki_4 < 4; ki_4++) {
                    if (permuted_1[ki_4] != -1) {
                        long long elem_1 = (long long)permuted_1[ki_4] * num_elems_in_padded_col + (long long)elem_index_1;
                        alignas(8) unsigned int vec_1[4];
                        {
                            uint4 _uv4_8 = *reinterpret_cast<const uint4*>(in_ptr + elem_1 * 8ll + 0);
                            vec_1[0 + 0] = _uv4_8.x;
                            vec_1[0 + 1] = _uv4_8.y;
                            vec_1[0 + 2] = _uv4_8.z;
                            vec_1[0 + 3] = _uv4_8.w;
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems_1[ki_4 * 8 + _pair * 2])[0]), "=f"((&input_elems_1[ki_4 * 8 + _pair * 2])[1])
                                : "r"(vec_1[_pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems_1[ki_4 * 8 + 2 + _pair * 2])[0]), "=f"((&input_elems_1[ki_4 * 8 + 2 + _pair * 2])[1])
                                : "r"(vec_1[1 + _pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems_1[ki_4 * 8 + 4 + _pair * 2])[0]), "=f"((&input_elems_1[ki_4 * 8 + 4 + _pair * 2])[1])
                                : "r"(vec_1[2 + _pair]));
                        }
                        #pragma unroll
                        for (int _pair = 0; _pair < 1; _pair++) {
                            asm volatile(
                                "{\n\t"
                                "shl.b32 %0, %2, 16;\n\t"
                                "and.b32 %1, %2, 0xffff0000;\n\t"
                                "}\n"
                                : "=f"((&input_elems_1[ki_4 * 8 + 6 + _pair * 2])[0]), "=f"((&input_elems_1[ki_4 * 8 + 6 + _pair * 2])[1])
                                : "r"(vec_1[3 + _pair]));
                        }
                    }
                }
                alignas(8) float scale_f32_1[4];
                unsigned int word0_1 = scale_smem[k_chunk_2 * 2];
                unsigned int word1_1 = scale_smem[k_chunk_2 * 2 + 1];
                float _cvt_f32_bf16_9;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_9) : "h"((uint16_t)(word0_1 & 65535)));
                scale_f32_1[0] = _cvt_f32_bf16_9;
                float _cvt_f32_bf16_10;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_10) : "h"((uint16_t)(word0_1 >> 16)));
                scale_f32_1[1] = _cvt_f32_bf16_10;
                float _cvt_f32_bf16_11;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_11) : "h"((uint16_t)(word1_1 & 65535)));
                scale_f32_1[2] = _cvt_f32_bf16_11;
                float _cvt_f32_bf16_12;
                asm("cvt.f32.bf16 %0, %1;" : "=f"(_cvt_f32_bf16_12) : "h"((uint16_t)(word1_1 >> 16)));
                scale_f32_1[3] = _cvt_f32_bf16_12;
                #pragma unroll
                for (int ki_5 = 0; ki_5 < 4; ki_5++) {
                    if (permuted_1[ki_5] != -1) {
                        #pragma unroll
                        for (int j_1 = 0; j_1 < 8; j_1++) {
                            float _fma_13;
                            asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(_fma_13) : "f"(scale_f32_1[ki_5]), "f"(input_elems_1[ki_5 * 8 + j_1]), "f"(thread_output_1[j_1]));
                            thread_output_1[j_1] = _fma_13;
                        }
                    }
                }
            }
            alignas(8) unsigned int packed_1[4];
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output_1[_lp*2 + 0], thread_output_1[_lp*2+1 + 0]));
                packed_1[_lp] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output_1[_lp*2 + 2], thread_output_1[_lp*2+1 + 2]));
                packed_1[_lp + 1] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output_1[_lp*2 + 4], thread_output_1[_lp*2+1 + 4]));
                packed_1[_lp + 2] = *(uint32_t*)&_bf2;
            }
            #pragma unroll
            for (int _lp = 0; _lp < 1; _lp++) {
                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(thread_output_1[_lp*2 + 6], thread_output_1[_lp*2+1 + 6]));
                packed_1[_lp + 3] = *(uint32_t*)&_bf2;
            }
            reinterpret_cast<int4*>(out_ptr + (offset + (long long)elem_index_1 * 8ll))[0] = reinterpret_cast<int4*>(packed_1)[0];
        }
    }
}

} // extern "C"
