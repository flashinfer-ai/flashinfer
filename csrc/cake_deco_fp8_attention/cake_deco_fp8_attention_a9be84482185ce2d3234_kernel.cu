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

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_a9be84482185ce2d3234(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, float* __restrict__ mean_k, float* __restrict__ v_scale_head, float* __restrict__ v_mean_head, float* __restrict__ B_rot, unsigned int* __restrict__ q8, unsigned int* __restrict__ qc8, unsigned int* __restrict__ k8, unsigned int* __restrict__ kc8, unsigned int* __restrict__ v8, float* __restrict__ q_scale, float* __restrict__ k_scale, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h, int v_stride_b, int v_stride_s, int v_stride_h)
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
    float* amax_part = reinterpret_cast<float*>(smem_raw + 0);
    const int amax_addr = smem + 0;
    unsigned int* bt_smem = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int bt_addr = smem + 0;
    unsigned int* hat_smem = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int hat_addr = smem + 0;
    unsigned int* del_smem = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int del_addr = smem + 0;
    float* vals_smem = reinterpret_cast<float*>(smem_raw + 64);
    const int vals_addr = smem + 64;

    // === Task calls (declaration order) ===
    int q_per_b = num_q_heads * num_q_blocks;
    int kv_per_b = num_kv_heads * num_kv_blocks;
    int tiles_per_b = q_per_b + 2 * kv_per_b;
    int batch = bid / tiles_per_b;
    int rem = bid % tiles_per_b;
    int sub = tid & 7;
    int trow = tid >> 3;
    int col_e = sub * 16;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (rem >= q_per_b + kv_per_b) {
        int v_rem = rem - q_per_b - kv_per_b;
        int h_kv_v = v_rem / num_kv_blocks;
        int blk_v = v_rem % num_kv_blocks;
        int bh_kv_v = batch * num_kv_heads + h_kv_v;
        int kv_start_v = ((is_varlen != 0) ? cu_seqlens_kv[batch] : 0);
        int s_kv_v = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - kv_start_v : seqlen_kv);
        int s_kv_pad_v = num_kv_blocks * 128;
        int tok_base_v = blk_v * 128;
        alignas(8) float vm_reg[16];
        alignas(8) float vs_reg[16];
        int vm_head_base = ((0) ? (bh_kv_v * num_kv_blocks + blk_v) * 128 : bh_kv_v * 128);
        #pragma unroll
        for (int quad = 0; quad < 4; quad++) {
            alignas(8) float vml[4];
            alignas(8) float vsl[4];
            {
                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm_head_base + col_e + quad * 4) + 0);
                vml[0 + 0] = _v4.x;
                vml[0 + 1] = _v4.y;
                vml[0 + 2] = _v4.z;
                vml[0 + 3] = _v4.w;
            }
            {
                float4 _v4 = *reinterpret_cast<const float4*>(v_scale_head + (bh_kv_v * 128 + col_e + quad * 4) + 0);
                vsl[0 + 0] = _v4.x;
                vsl[0 + 1] = _v4.y;
                vsl[0 + 2] = _v4.z;
                vsl[0 + 3] = _v4.w;
            }
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                vm_reg[quad * 4 + e] = vml[e];
                float _rcp_2 = __frcp_rn(vsl[e]);
                vs_reg[quad * 4 + e] = _rcp_2;
            }
        }
        int v_base = ((is_varlen != 0) ? kv_start_v * v_stride_s : batch * v_stride_b) + h_kv_v * v_stride_h + col_e;
        #pragma unroll
        for (int ps = 0; ps < 4; ps++) {
            int vtok = tok_base_v + ps * 32 + trow;
            int vvalid = ((vtok < s_kv_v) ? 1 : 0);
            alignas(8) unsigned int vw[4];
            if (vvalid == 1) {
                alignas(8) float vload[16];
                {
                    const uint4* _vptr_3 = reinterpret_cast<const uint4*>(V + (v_base + vtok * v_stride_s) + 0);
                    uint4 _vld_3[2];
                    #pragma unroll
                    for (int _blk = 0; _blk < 2; _blk++) {
                        _vld_3[_blk] = _vptr_3[_blk];
                        uint32_t* _vpairs_3 = reinterpret_cast<uint32_t*>(&_vld_3[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_3[_pair]) << 16);
                            (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_3[_pair]) & 0xffff0000u);
                        }
                    }
                }
                #pragma unroll
                for (int w = 0; w < 4; w++) {
                    float v0 = (vload[4 * w] - vm_reg[4 * w]) * vs_reg[4 * w];
                    float v1 = (vload[4 * w + 1] - vm_reg[4 * w + 1]) * vs_reg[4 * w + 1];
                    float v2 = (vload[4 * w + 2] - vm_reg[4 * w + 2]) * vs_reg[4 * w + 2];
                    float v3 = (vload[4 * w + 3] - vm_reg[4 * w + 3]) * vs_reg[4 * w + 3];
                    uint16_t _cvt_satfinite_e4m3x2_f32_5;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_5) : "f"(v1), "f"(v0));
                    uint16_t _cvt_satfinite_e4m3x2_f32_6;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_6) : "f"(v3), "f"(v2));
                    uint32_t _mov_b32_pack_u16x2_4;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_4) : "h"(_cvt_satfinite_e4m3x2_f32_5), "h"(_cvt_satfinite_e4m3x2_f32_6));
                    vw[w] = _mov_b32_pack_u16x2_4;
                }
            } else {
                #pragma unroll
                for (int w_1 = 0; w_1 < 4; w_1++) {
                    vw[w_1] = 0;
                }
            }
            long long v_word = ((long long)bh_kv_v * (long long)s_kv_pad_v + (long long)vtok) * 32ll + (long long)(col_e >> 2);
            reinterpret_cast<int4*>(v8 + v_word)[0] = reinterpret_cast<int4*>(vw)[0];
        }
    } else {
        int is_k = ((rem >= q_per_b) ? 1 : 0);
        int group = num_q_heads / num_kv_heads;
        int k_rem = rem - q_per_b;
        int h_cur = ((is_k == 1) ? k_rem / num_kv_blocks : rem / num_q_blocks);
        int blk = ((is_k == 1) ? k_rem % num_kv_blocks : rem % num_q_blocks);
        int h_kv = ((is_k == 1) ? h_cur : h_cur / group);
        int bh_cur = batch * ((is_k == 1) ? num_kv_heads : num_q_heads) + h_cur;
        int bh_kv = batch * num_kv_heads + h_kv;
        int n_blks = ((is_k == 1) ? num_kv_blocks : num_q_blocks);
        int s_pad = n_blks * 128;
        int tok_base = blk * 128;
        int col_u32 = col_e >> 1;
        float sgn_hi = (((105 >> sub & 1) == 1) ? -1.0f : 1.0f);
        int seq_start = 0;
        int s_len = ((is_k == 1) ? seqlen_kv : seqlen_q);
        if (is_varlen != 0) {
            if (is_k == 1) {
                seq_start = cu_seqlens_kv[batch];
                s_len = cu_seqlens_kv[batch + 1] - seq_start;
            } else {
                seq_start = cu_seqlens_q[batch];
                s_len = cu_seqlens_q[batch + 1] - seq_start;
            }
        }
        alignas(8) float mk[16];
        if (is_k == 1) {
            #pragma unroll
            for (int quad_1 = 0; quad_1 < 4; quad_1++) {
                alignas(8) float mload[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e + quad_1 * 4) + 0);
                    mload[0 + 0] = _v4.x;
                    mload[0 + 1] = _v4.y;
                    mload[0 + 2] = _v4.z;
                    mload[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int e_1 = 0; e_1 < 4; e_1++) {
                    mk[quad_1 * 4 + e_1] = mload[e_1];
                }
            }
        }
        int stride_b = ((is_k == 1) ? k_stride_b : q_stride_b);
        int stride_s = ((is_k == 1) ? k_stride_s : q_stride_s);
        int stride_h = ((is_k == 1) ? k_stride_h : q_stride_h);
        int src_base = ((is_varlen != 0) ? seq_start * stride_s : batch * stride_b) + h_cur * stride_h + col_e;
        alignas(8) float tmp[16];
        alignas(8) float row_buf[16];
        alignas(8) float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int ps_1 = 0; ps_1 < 4; ps_1++) {
            int tok = tok_base + ps_1 * 32 + trow;
            int valid = ((tok < s_len) ? 1 : 0);
            alignas(8) float xload[16];
            if (valid == 1) {
                if (is_k == 1) {
                    {
                        const uint4* _vptr_8 = reinterpret_cast<const uint4*>(K + (src_base + tok * stride_s) + 0);
                        uint4 _vld_8[2];
                        #pragma unroll
                        for (int _blk = 0; _blk < 2; _blk++) {
                            _vld_8[_blk] = _vptr_8[_blk];
                            uint32_t* _vpairs_8 = reinterpret_cast<uint32_t*>(&_vld_8[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&xload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_8[_pair]) << 16);
                                (&xload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_8[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_2 = 0; e_2 < 16; e_2++) {
                        float _sub_9;
                        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_9) : "f"(xload[e_2]), "f"(mk[e_2]));
                        row_buf[e_2] = _sub_9;
                    }
                } else {
                    {
                        const uint4* _vptr_10 = reinterpret_cast<const uint4*>(Q + (src_base + tok * stride_s) + 0);
                        uint4 _vld_10[2];
                        #pragma unroll
                        for (int _blk = 0; _blk < 2; _blk++) {
                            _vld_10[_blk] = _vptr_10[_blk];
                            uint32_t* _vpairs_10 = reinterpret_cast<uint32_t*>(&_vld_10[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&xload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_10[_pair]) << 16);
                                (&xload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_10[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_3 = 0; e_3 < 16; e_3++) {
                        row_buf[e_3] = xload[e_3];
                    }
                }
            } else {
                #pragma unroll
                for (int e_4 = 0; e_4 < 16; e_4++) {
                    row_buf[e_4] = 0.0f;
                }
            }
            #pragma unroll
            for (int ix = 0; ix < 16; ix++) {
                float sgn_lo = (((46290 >> ix & 1) == 1) ? -0.088388346f : 0.088388346f);
                row_buf[ix] = row_buf[ix] * (sgn_hi * sgn_lo);
            }
            #pragma unroll
            for (int sb = 0; sb < 4; sb++) {
                int step = 1 << sb;
                #pragma unroll
                for (int ix_1 = 0; ix_1 < 16; ix_1++) {
                    tmp[ix_1] = (((ix_1 & step) != 0) ? row_buf[ix_1 ^ step] - row_buf[ix_1] : row_buf[ix_1] + row_buf[ix_1 ^ step]);
                }
                #pragma unroll
                for (int k1 = 0; k1 < 16; k1++) {
                    row_buf[k1] = tmp[k1];
                }
            }
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                int delta = 1 << k;
                int neg = sub >> k & 1;
                #pragma unroll
                for (int k1_1 = 0; k1_1 < 16; k1_1++) {
                    float t_val = __shfl_xor_sync(0xFFFFFFFF, row_buf[k1_1], delta);
                    row_buf[k1_1] = ((neg == 1) ? t_val - row_buf[k1_1] : row_buf[k1_1] + t_val);
                }
            }
            #pragma unroll
            for (int e_5 = 0; e_5 < 16; e_5++) {
                float xv = ((valid == 1) ? row_buf[e_5] : 0.0f);
                if (ps_1 < 2) {
                    vals[ps_1 * 16 + e_5] = xv;
                } else {
                    vals_smem[((ps_1 - 2) * 32 + trow) * 132 + col_e + e_5] = xv;
                }
                amax = fmaxf(amax, fabsf(xv));
            }
        }
        #pragma unroll
        for (int stage = 0; stage < 5; stage++) {
            float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, amax, 16 >> stage);
            amax = fmaxf(amax, _shfl_xor_sync_11);
        }
        if (lane == 0) {
            amax_part[warp] = amax;
        }
        __syncthreads();
        amax = amax_part[lane & 7];
        #pragma unroll
        for (int stage_1 = 0; stage_1 < 3; stage_1++) {
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, amax, 4 >> stage_1);
            amax = fmaxf(amax, _shfl_xor_sync_12);
        }
        amax = fmaxf(amax, 1e-12f);
        float sc = __fdiv_rn(amax, 448.0f);
        float inv_s = __fdiv_rn(448.0f, amax);
        if (tid == 0) {
            if (is_k == 1) {
                *(reinterpret_cast<float*>(k_scale + (bh_cur * n_blks + blk)) + (0)) = sc;
            } else {
                *(reinterpret_cast<float*>(q_scale + (bh_cur * n_blks + blk)) + (0)) = sc;
            }
        }
        #pragma unroll
        for (int ps_2 = 0; ps_2 < 4; ps_2++) {
            int row_l = ps_2 * 32 + trow;
            int tok2 = tok_base + row_l;
            int valid2 = ((tok2 < s_len) ? 1 : 0);
            alignas(8) unsigned int xw[4];
            if (ps_2 < 2) {
                int smem_off = row_l * 68 + col_u32;
                #pragma unroll
                for (int w_2 = 0; w_2 < 4; w_2++) {
                    float x0 = vals[ps_2 * 16 + 4 * w_2] * inv_s;
                    float x1 = vals[ps_2 * 16 + 4 * w_2 + 1] * inv_s;
                    float x2 = vals[ps_2 * 16 + 4 * w_2 + 2] * inv_s;
                    float x3 = vals[ps_2 * 16 + 4 * w_2 + 3] * inv_s;
                    uint16_t p_lo;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo) : "f"(x1), "f"(x0));
                    uint16_t p_hi;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi) : "f"(x3), "f"(x2));
                    uint32_t word;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(word) : "h"(p_lo), "h"(p_hi));
                    xw[w_2] = word;
                }
            } else {
                int v_off = ((ps_2 - 2) * 32 + trow) * 132 + col_e;
                #pragma unroll
                for (int w_3 = 0; w_3 < 4; w_3++) {
                    float x0_1 = vals_smem[v_off + 4 * w_3] * inv_s;
                    float x1_1 = vals_smem[v_off + 4 * w_3 + 1] * inv_s;
                    float x2_1 = vals_smem[v_off + 4 * w_3 + 2] * inv_s;
                    float x3_1 = vals_smem[v_off + 4 * w_3 + 3] * inv_s;
                    uint16_t _cvt_satfinite_e4m3x2_f32_14;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_14) : "f"(x1_1), "f"(x0_1));
                    uint16_t _cvt_satfinite_e4m3x2_f32_15;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_15) : "f"(x3_1), "f"(x2_1));
                    uint32_t _mov_b32_pack_u16x2_13;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_13) : "h"(_cvt_satfinite_e4m3x2_f32_14), "h"(_cvt_satfinite_e4m3x2_f32_15));
                    xw[w_3] = _mov_b32_pack_u16x2_13;
                }
            }
            long long out_word = ((long long)bh_cur * (long long)s_pad + (long long)tok2) * 32ll + (long long)(col_e >> 2);
            if (is_k == 1) {
                reinterpret_cast<int4*>(k8 + out_word)[0] = reinterpret_cast<int4*>(xw)[0];
            } else {
                reinterpret_cast<int4*>(q8 + out_word)[0] = reinterpret_cast<int4*>(xw)[0];
            }
        }
    }
}

} // extern "C"
