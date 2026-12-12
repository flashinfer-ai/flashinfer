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
kernel_cake_deco_fp8_attention_80bcfd9e7791335428f7(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, float* __restrict__ mean_k, float* __restrict__ v_scale, float* __restrict__ v_mean_in, float* __restrict__ B_rot, unsigned int* __restrict__ q8, unsigned int* __restrict__ qc8, unsigned int* __restrict__ k8, unsigned int* __restrict__ kc8, unsigned int* __restrict__ vt8, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_mean_scaled, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int num_live_kv_blocks, int num_kv_slabs, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h, int v_stride_b, int v_stride_s, int v_stride_h)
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
    float* amax_part = reinterpret_cast<float*>(smem_raw + 0);
    const int amax_addr = smem + 0;
    float* vm_smem = reinterpret_cast<float*>(smem_raw + 64);
    const int vm_addr = smem + 64;
    float* vs_smem = reinterpret_cast<float*>(smem_raw + 576);
    const int vs_addr = smem + 576;
    unsigned int* bt_smem = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int bt_addr = smem + 0;
    unsigned int* hat_smem = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int hat_addr = smem + 0;
    unsigned int* del_smem = reinterpret_cast<unsigned int*>(smem_raw + 0);
    const int del_addr = smem + 0;

    // === Task calls (declaration order) ===
    int q_per_b = num_q_heads * num_q_blocks;
    int kv_per_b = num_kv_heads * num_kv_blocks;
    int tiles_per_b = q_per_b + 2 * kv_per_b;
    int batch = bid / tiles_per_b;
    int rem = bid % tiles_per_b;
    int sub = tid & 7;
    int trow = tid >> 3;
    int col_e = sub * 8;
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
        if (tid < 64) {
            float vs_val = v_scale[bh_kv_v * 64 + tid];
            vs_smem[tid] = vs_val;
            vm_smem[tid] = v_mean_in[bh_kv_v * 64 + tid];
        }
        __syncthreads();
        int cg = tid >> 5;
        int chunk = tid >> 3 & 3;
        int half = tid >> 2 & 1;
        int t4 = tid & 3;
        if (cg < 4) {
            alignas(8) float vm_c[16];
            alignas(8) float vs_inv[16];
            #pragma unroll
            for (int e = 0; e < 16; e++) {
                vm_c[e] = vm_smem[cg * 16 + e];
                float _rcp_0 = __frcp_rn(vs_smem[cg * 16 + e]);
                vs_inv[e] = _rcp_0;
            }
            int v_base = ((is_varlen != 0) ? kv_start_v * v_stride_s : batch * v_stride_b) + h_kv_v * v_stride_h + cg * 16;
            alignas(8) float vq[64];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int key_local = chunk * 32 + half * 16 + (i >> 1) * 8 + 2 * t4 + (i & 1);
                int vtok = tok_base_v + key_local;
                int vvalid = ((vtok < s_kv_v) ? 1 : 0);
                if (vvalid == 1) {
                    alignas(8) float vload[16];
                    {
                        const uint4* _vptr_1 = reinterpret_cast<const uint4*>(V + (v_base + vtok * v_stride_s) + 0);
                        uint4 _vld_1[2];
                        #pragma unroll
                        for (int _blk = 0; _blk < 2; _blk++) {
                            _vld_1[_blk] = _vptr_1[_blk];
                            uint32_t* _vpairs_1 = reinterpret_cast<uint32_t*>(&_vld_1[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) << 16);
                                (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_1[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_1 = 0; e_1 < 16; e_1++) {
                        vq[i * 16 + e_1] = (vload[e_1] - vm_c[e_1]) * vs_inv[e_1];
                    }
                } else {
                    #pragma unroll
                    for (int e_2 = 0; e_2 < 16; e_2++) {
                        vq[i * 16 + e_2] = 0.0f;
                    }
                }
            }
            int vt_word = (bh_kv_v * 64 + cg * 16) * s_kv_pad_v + tok_base_v + chunk * 32 + half * 16 + 4 * t4 >> 2;
            #pragma unroll
            for (int e_3 = 0; e_3 < 16; e_3++) {
                uint16_t _cvt_satfinite_e4m3x2_f32_2;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_2) : "f"(vq[16 + e_3]), "f"(vq[e_3]));
                uint16_t _cvt_satfinite_e4m3x2_f32_3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_3) : "f"(vq[48 + e_3]), "f"(vq[32 + e_3]));
                uint32_t w_v;
                asm("mov.b32 %0, {%1, %2};" : "=r"(w_v) : "h"(_cvt_satfinite_e4m3x2_f32_2), "h"(_cvt_satfinite_e4m3x2_f32_3));
                *(reinterpret_cast<unsigned int*>(vt8 + (vt_word + e_3 * (s_kv_pad_v >> 2))) + (0)) = w_v;
            }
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
        alignas(8) float mk[8];
        if (is_k == 1) {
            #pragma unroll
            for (int quad = 0; quad < 2; quad++) {
                alignas(8) float mload[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 64 + col_e + quad * 4) + 0);
                    mload[0 + 0] = _v4.x;
                    mload[0 + 1] = _v4.y;
                    mload[0 + 2] = _v4.z;
                    mload[0 + 3] = _v4.w;
                }
                #pragma unroll
                for (int e_4 = 0; e_4 < 4; e_4++) {
                    mk[quad * 4 + e_4] = mload[e_4];
                }
            }
        }
        int stride_b = ((is_k == 1) ? k_stride_b : q_stride_b);
        int stride_s = ((is_k == 1) ? k_stride_s : q_stride_s);
        int stride_h = ((is_k == 1) ? k_stride_h : q_stride_h);
        int src_base = ((is_varlen != 0) ? seq_start * stride_s : batch * stride_b) + h_cur * stride_h + col_e;
        alignas(8) float tmp[8];
        alignas(8) float row_buf[8];
        alignas(8) float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int ps = 0; ps < 4; ps++) {
            int tok = tok_base + ps * 32 + trow;
            int valid = ((tok < s_len) ? 1 : 0);
            alignas(8) float xload[8];
            if (valid == 1) {
                if (is_k == 1) {
                    {
                        const uint4* _vptr_5 = reinterpret_cast<const uint4*>(K + (src_base + tok * stride_s) + 0);
                        uint4 _vld_5[1];
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vld_5[_blk] = _vptr_5[_blk];
                            uint32_t* _vpairs_5 = reinterpret_cast<uint32_t*>(&_vld_5[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&xload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_5[_pair]) << 16);
                                (&xload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_5[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_5 = 0; e_5 < 8; e_5++) {
                        float _sub_6;
                        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_6) : "f"(xload[e_5]), "f"(mk[e_5]));
                        row_buf[e_5] = _sub_6;
                    }
                } else {
                    {
                        const uint4* _vptr_7 = reinterpret_cast<const uint4*>(Q + (src_base + tok * stride_s) + 0);
                        uint4 _vld_7[1];
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vld_7[_blk] = _vptr_7[_blk];
                            uint32_t* _vpairs_7 = reinterpret_cast<uint32_t*>(&_vld_7[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&xload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_7[_pair]) << 16);
                                (&xload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_7[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_6 = 0; e_6 < 8; e_6++) {
                        row_buf[e_6] = xload[e_6];
                    }
                }
            } else {
                #pragma unroll
                for (int e_7 = 0; e_7 < 8; e_7++) {
                    row_buf[e_7] = 0.0f;
                }
            }
            #pragma unroll
            for (int ix = 0; ix < 8; ix++) {
                float sgn_lo = (((46290 >> ix & 1) == 1) ? -0.125f : 0.125f);
                row_buf[ix] = row_buf[ix] * (sgn_hi * sgn_lo);
            }
            #pragma unroll
            for (int sb = 0; sb < 3; sb++) {
                int step = 1 << sb;
                #pragma unroll
                for (int ix_1 = 0; ix_1 < 8; ix_1++) {
                    tmp[ix_1] = (((ix_1 & step) != 0) ? row_buf[ix_1 ^ step] - row_buf[ix_1] : row_buf[ix_1] + row_buf[ix_1 ^ step]);
                }
                #pragma unroll
                for (int k1 = 0; k1 < 8; k1++) {
                    row_buf[k1] = tmp[k1];
                }
            }
            #pragma unroll
            for (int k = 0; k < 3; k++) {
                int delta = 1 << k;
                int neg = sub >> k & 1;
                #pragma unroll
                for (int k1_1 = 0; k1_1 < 8; k1_1++) {
                    float t_val = __shfl_xor_sync(0xFFFFFFFF, row_buf[k1_1], delta);
                    row_buf[k1_1] = ((neg == 1) ? t_val - row_buf[k1_1] : row_buf[k1_1] + t_val);
                }
            }
            #pragma unroll
            for (int e_8 = 0; e_8 < 8; e_8++) {
                float xv = ((valid == 1) ? row_buf[e_8] : 0.0f);
                vals[ps * 8 + e_8] = xv;
                amax = fmaxf(amax, fabsf(xv));
            }
        }
        #pragma unroll
        for (int stage = 0; stage < 5; stage++) {
            float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, amax, 16 >> stage);
            amax = fmaxf(amax, _shfl_xor_sync_8);
        }
        if (lane == 0) {
            amax_part[warp] = amax;
        }
        __syncthreads();
        amax = amax_part[lane & 7];
        #pragma unroll
        for (int stage_1 = 0; stage_1 < 3; stage_1++) {
            float _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, amax, 4 >> stage_1);
            amax = fmaxf(amax, _shfl_xor_sync_9);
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
        for (int ps_1 = 0; ps_1 < 4; ps_1++) {
            int row_l = ps_1 * 32 + trow;
            int tok2 = tok_base + row_l;
            int valid2 = ((tok2 < s_len) ? 1 : 0);
            alignas(8) unsigned int xw[2];
            int smem_off = row_l * 36 + col_u32;
            #pragma unroll
            for (int w = 0; w < 2; w++) {
                float x0 = vals[ps_1 * 8 + 4 * w] * inv_s;
                float x1 = vals[ps_1 * 8 + 4 * w + 1] * inv_s;
                float x2 = vals[ps_1 * 8 + 4 * w + 2] * inv_s;
                float x3 = vals[ps_1 * 8 + 4 * w + 3] * inv_s;
                uint16_t p_lo;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo) : "f"(x1), "f"(x0));
                uint16_t p_hi;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi) : "f"(x3), "f"(x2));
                uint32_t word;
                asm("mov.b32 %0, {%1, %2};" : "=r"(word) : "h"(p_lo), "h"(p_hi));
                xw[w] = word;
            }
            if (is_k == 1) {
                int k64_slab = blk >> 1;
                int k64_sub = blk & 1;
                int k8_word = (bh_cur * (s_pad >> 1) + k64_slab * 128 + row_l) * 32 + k64_sub * 16 + (col_e >> 2);
                reinterpret_cast<int2*>(k8 + k8_word)[0] = reinterpret_cast<int2*>(xw)[0];
            } else {
                int q64_half = ps_1 >> 1;
                int q64_row = (ps_1 & 1) * 32 + trow;
                int q8_word = (bh_cur * (s_pad >> 1) + blk * 64 + q64_row) * 32 + q64_half * 16 + (col_e >> 2);
                reinterpret_cast<int2*>(q8 + q8_word)[0] = reinterpret_cast<int2*>(xw)[0];
            }
        }
    }
}

} // extern "C"
