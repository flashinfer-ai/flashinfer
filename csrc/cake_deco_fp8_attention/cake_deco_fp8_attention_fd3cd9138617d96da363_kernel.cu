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


__device__ __forceinline__ __half2 __as_f16x2(unsigned int v) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __half2(raw);
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_fd3cd9138617d96da363(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, float* __restrict__ mean_k, float* __restrict__ v_scale_head, float* __restrict__ v_mean_head, float* __restrict__ B_rot, unsigned int* __restrict__ q8, unsigned int* __restrict__ qc8, unsigned int* __restrict__ k8, unsigned int* __restrict__ kc8, unsigned int* __restrict__ v8, float* __restrict__ q_scale, float* __restrict__ k_scale, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h, int v_stride_b, int v_stride_s, int v_stride_h)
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
    unsigned int* bt_smem = reinterpret_cast<unsigned int*>(smem_raw + 64);
    const int bt_addr = smem + 64;
    unsigned int* hat_smem = reinterpret_cast<unsigned int*>(smem_raw + 4672);
    const int hat_addr = smem + 4672;
    unsigned int* del_smem = reinterpret_cast<unsigned int*>(smem_raw + 23104);
    const int del_addr = smem + 23104;
    float* vals_smem = reinterpret_cast<float*>(smem_raw + 0);
    const int vals_addr = smem + 0;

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
        alignas(8) float vm_reg[8];
        alignas(8) float vs_reg[8];
        int vm_head_base = ((0) ? (bh_kv_v * num_kv_blocks + blk_v) * 64 : bh_kv_v * 64);
        #pragma unroll
        for (int quad = 0; quad < 2; quad++) {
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
                float4 _v4 = *reinterpret_cast<const float4*>(v_scale_head + (bh_kv_v * 64 + col_e + quad * 4) + 0);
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
            alignas(8) unsigned int vw[2];
            if (vvalid == 1) {
                alignas(8) float vload[8];
                {
                    const uint4* _vptr_3 = reinterpret_cast<const uint4*>(V + (v_base + vtok * v_stride_s) + 0);
                    uint4 _vld_3[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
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
                for (int w = 0; w < 2; w++) {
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
                for (int w_1 = 0; w_1 < 2; w_1++) {
                    vw[w_1] = 0;
                }
            }
            long long v_word = ((long long)bh_kv_v * (long long)s_kv_pad_v + (long long)vtok) * 16ll + (long long)(col_e >> 2);
            reinterpret_cast<int2*>(v8 + v_word)[0] = reinterpret_cast<int2*>(vw)[0];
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
        int b_head_off = bh_kv * 2048;
        #pragma unroll 1
        for (int bi = 0; bi < 4; bi++) {
            int lin = tid + bi * 256;
            int dp = lin / 32;
            int cm = lin % 32;
            float b0 = B_rot[b_head_off + 2 * dp * 32 + cm];
            float b1 = B_rot[b_head_off + (2 * dp + 1) * 32 + cm];
            uint32_t _cvt_rn_f16x2_f32_7;
            asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_7) : "f"(b1), "f"(b0));
            bt_smem[cm * 36 + dp] = _cvt_rn_f16x2_f32_7;
        }
        alignas(8) float mk[8];
        if (is_k == 1) {
            #pragma unroll
            for (int quad_1 = 0; quad_1 < 2; quad_1++) {
                alignas(8) float mload[4];
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 64 + col_e + quad_1 * 4) + 0);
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
        alignas(8) float tmp[8];
        alignas(8) float row_buf[8];
        alignas(8) float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int ps_1 = 0; ps_1 < 4; ps_1++) {
            int tok = tok_base + ps_1 * 32 + trow;
            int valid = ((tok < s_len) ? 1 : 0);
            alignas(8) float xload[8];
            if (valid == 1) {
                if (is_k == 1) {
                    {
                        const uint4* _vptr_9 = reinterpret_cast<const uint4*>(K + (src_base + tok * stride_s) + 0);
                        uint4 _vld_9[1];
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vld_9[_blk] = _vptr_9[_blk];
                            uint32_t* _vpairs_9 = reinterpret_cast<uint32_t*>(&_vld_9[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&xload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_9[_pair]) << 16);
                                (&xload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_9[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_2 = 0; e_2 < 8; e_2++) {
                        float _sub_10;
                        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_10) : "f"(xload[e_2]), "f"(mk[e_2]));
                        row_buf[e_2] = _sub_10;
                    }
                } else {
                    {
                        const uint4* _vptr_11 = reinterpret_cast<const uint4*>(Q + (src_base + tok * stride_s) + 0);
                        uint4 _vld_11[1];
                        #pragma unroll
                        for (int _blk = 0; _blk < 1; _blk++) {
                            _vld_11[_blk] = _vptr_11[_blk];
                            uint32_t* _vpairs_11 = reinterpret_cast<uint32_t*>(&_vld_11[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&xload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_11[_pair]) << 16);
                                (&xload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_11[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_3 = 0; e_3 < 8; e_3++) {
                        row_buf[e_3] = xload[e_3];
                    }
                }
            } else {
                #pragma unroll
                for (int e_4 = 0; e_4 < 8; e_4++) {
                    row_buf[e_4] = 0.0f;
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
            for (int e_5 = 0; e_5 < 8; e_5++) {
                float xv = ((valid == 1) ? row_buf[e_5] : 0.0f);
                vals[ps_1 * 8 + e_5] = xv;
                amax = fmaxf(amax, fabsf(xv));
            }
        }
        #pragma unroll
        for (int stage = 0; stage < 5; stage++) {
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, amax, 16 >> stage);
            amax = fmaxf(amax, _shfl_xor_sync_12);
        }
        if (lane == 0) {
            amax_part[warp] = amax;
        }
        __syncthreads();
        amax = amax_part[lane & 7];
        #pragma unroll
        for (int stage_1 = 0; stage_1 < 3; stage_1++) {
            float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, amax, 4 >> stage_1);
            amax = fmaxf(amax, _shfl_xor_sync_13);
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
            alignas(8) unsigned int xw[2];
            int smem_off = row_l * 36 + col_u32;
            #pragma unroll
            for (int w_2 = 0; w_2 < 2; w_2++) {
                float x0 = vals[ps_2 * 8 + 4 * w_2] * inv_s;
                float x1 = vals[ps_2 * 8 + 4 * w_2 + 1] * inv_s;
                float x2 = vals[ps_2 * 8 + 4 * w_2 + 2] * inv_s;
                float x3 = vals[ps_2 * 8 + 4 * w_2 + 3] * inv_s;
                uint16_t p_lo;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo) : "f"(x1), "f"(x0));
                uint16_t p_hi;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi) : "f"(x3), "f"(x2));
                uint32_t word;
                asm("mov.b32 %0, {%1, %2};" : "=r"(word) : "h"(p_lo), "h"(p_hi));
                xw[w_2] = word;
                uint32_t h_lo;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_lo) : "h"((uint16_t)((uint16_t)(word & 65535))));
                uint32_t h_hi;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_hi) : "h"((uint16_t)((uint16_t)(word >> 16))));
                float2 f_lo = __half22float2(__as_f16x2(h_lo));
                float2 f_hi = __half22float2(__as_f16x2(h_hi));
                uint32_t d_lo;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d_lo) : "f"(x1 - f_lo.y), "f"(x0 - f_lo.x));
                uint32_t d_hi;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d_hi) : "f"(x3 - f_hi.y), "f"(x2 - f_hi.x));
                hat_smem[smem_off + 2 * w_2] = ((valid2 == 1) ? h_lo : 0);
                hat_smem[smem_off + 2 * w_2 + 1] = ((valid2 == 1) ? h_hi : 0);
                del_smem[smem_off + 2 * w_2] = ((valid2 == 1) ? d_lo : 0);
                del_smem[smem_off + 2 * w_2 + 1] = ((valid2 == 1) ? d_hi : 0);
            }
            long long out_word = ((long long)bh_cur * (long long)s_pad + (long long)tok2) * 16ll + (long long)(col_e >> 2);
            if (is_k == 1) {
                reinterpret_cast<int2*>(k8 + out_word)[0] = reinterpret_cast<int2*>(xw)[0];
            } else {
                reinterpret_cast<int2*>(q8 + out_word)[0] = reinterpret_cast<int2*>(xw)[0];
            }
        }
        __syncthreads();
        int comp_words = 16;
        long long comp_base_word = ((long long)bh_cur * (long long)s_pad + (long long)tok_base) * (long long)comp_words;
        int gid = lane >> 2;
        int tid4 = lane & 3;
        int b_lane_off = (((lane >> 4) * 8 + (lane & 7)) * 36 + (lane >> 3 & 1) * 4) * 4;
        int row0 = warp * 16 + gid;
        int row1 = row0 + 8;
        unsigned int a_row_byte = (unsigned int)(((warp * 16 + (lane & 15)) * 36 + (lane >> 4) * 4) * 4);
        alignas(8) float acc_hat[16];
        alignas(8) float acc_del[16];
        #pragma unroll
        for (int z = 0; z < 16; z++) {
            acc_hat[z] = 0.0f;
            acc_del[z] = 0.0f;
        }
        #pragma unroll 2
        for (int k16 = 0; k16 < 4; k16++) {
            unsigned int k_byte = (unsigned int)(k16 * 32);
            alignas(8) unsigned int b_frag[8];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                : "r"(bt_addr + (unsigned int)b_lane_off + k_byte)
                : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                : "r"(bt_addr + (unsigned int)(2304 + b_lane_off) + k_byte)
                : "memory");
            alignas(8) unsigned int a_f[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_f[0]), "=r"(a_f[1]), "=r"(a_f[2]), "=r"(a_f[3])
                : "r"(hat_addr + a_row_byte + k_byte)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[0]), "+f"(acc_hat[1]), "+f"(acc_hat[2]), "+f"(acc_hat[3])
                : "r"(a_f[0]), "r"(a_f[1]), "r"(a_f[2]), "r"(a_f[3]), "r"(b_frag[0]), "r"(b_frag[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[4]), "+f"(acc_hat[(4) + 1]), "+f"(acc_hat[(4) + 2]), "+f"(acc_hat[(4) + 3])
                : "r"(a_f[0]), "r"(a_f[1]), "r"(a_f[2]), "r"(a_f[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[8]), "+f"(acc_hat[(8) + 1]), "+f"(acc_hat[(8) + 2]), "+f"(acc_hat[(8) + 3])
                : "r"(a_f[0]), "r"(a_f[1]), "r"(a_f[2]), "r"(a_f[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[12]), "+f"(acc_hat[(12) + 1]), "+f"(acc_hat[(12) + 2]), "+f"(acc_hat[(12) + 3])
                : "r"(a_f[0]), "r"(a_f[1]), "r"(a_f[2]), "r"(a_f[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
            alignas(8) unsigned int a_f_0[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_f_0[0]), "=r"(a_f_0[1]), "=r"(a_f_0[2]), "=r"(a_f_0[3])
                : "r"(del_addr + a_row_byte + k_byte)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[0]), "+f"(acc_del[1]), "+f"(acc_del[2]), "+f"(acc_del[3])
                : "r"(a_f_0[0]), "r"(a_f_0[1]), "r"(a_f_0[2]), "r"(a_f_0[3]), "r"(b_frag[0]), "r"(b_frag[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[4]), "+f"(acc_del[(4) + 1]), "+f"(acc_del[(4) + 2]), "+f"(acc_del[(4) + 3])
                : "r"(a_f_0[0]), "r"(a_f_0[1]), "r"(a_f_0[2]), "r"(a_f_0[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[8]), "+f"(acc_del[(8) + 1]), "+f"(acc_del[(8) + 2]), "+f"(acc_del[(8) + 3])
                : "r"(a_f_0[0]), "r"(a_f_0[1]), "r"(a_f_0[2]), "r"(a_f_0[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[12]), "+f"(acc_del[(12) + 1]), "+f"(acc_del[(12) + 2]), "+f"(acc_del[(12) + 3])
                : "r"(a_f_0[0]), "r"(a_f_0[1]), "r"(a_f_0[2]), "r"(a_f_0[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
        }
        long long off0_f = comp_base_word + (long long)(row0 * comp_words + (tid4 >> 1));
        long long off1_f = comp_base_word + (long long)(row1 * comp_words + (tid4 >> 1));
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            uint16_t h0_p;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0_p) : "f"(acc_hat[4 * nt + 1] * 0.0625f), "f"(acc_hat[4 * nt] * 0.0625f));
            uint16_t h1_p;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1_p) : "f"(acc_hat[4 * nt + 3] * 0.0625f), "f"(acc_hat[4 * nt + 2] * 0.0625f));
            uint16_t d0_p;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d0_p) : "f"(acc_del[4 * nt + 1] * 16.0f), "f"(acc_del[4 * nt] * 16.0f));
            uint16_t d1_p;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d1_p) : "f"(acc_del[4 * nt + 3] * 16.0f), "f"(acc_del[4 * nt + 2] * 16.0f));
            unsigned int h0_peer = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)h0_p, 1);
            unsigned int h1_peer = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)h1_p, 1);
            unsigned int d0_peer = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)d0_p, 1);
            unsigned int d1_peer = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)d1_p, 1);
            if ((tid4 & 1) == 0) {
                uint32_t wh0;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wh0) : "h"(h0_p), "h"((uint16_t)h0_peer));
                uint32_t wh1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wh1) : "h"(h1_p), "h"((uint16_t)h1_peer));
                uint32_t wd0;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wd0) : "h"(d0_p), "h"((uint16_t)d0_peer));
                uint32_t wd1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wd1) : "h"(d1_p), "h"((uint16_t)d1_peer));
                if (is_k == 1) {
                    if (is_k == 1) {
                        *(reinterpret_cast<unsigned int*>(kc8 + (off0_f + (long long)(nt * 2))) + (0)) = wh0;
                        *(reinterpret_cast<unsigned int*>(kc8 + (off1_f + (long long)(nt * 2))) + (0)) = wh1;
                    } else {
                        *(reinterpret_cast<unsigned int*>(qc8 + (off0_f + (long long)(nt * 2))) + (0)) = wh0;
                        *(reinterpret_cast<unsigned int*>(qc8 + (off1_f + (long long)(nt * 2))) + (0)) = wh1;
                    }
                    if (is_k == 1) {
                        *(reinterpret_cast<unsigned int*>(kc8 + (off0_f + (long long)(8 + nt * 2))) + (0)) = wd0;
                        *(reinterpret_cast<unsigned int*>(kc8 + (off1_f + (long long)(8 + nt * 2))) + (0)) = wd1;
                    } else {
                        *(reinterpret_cast<unsigned int*>(qc8 + (off0_f + (long long)(8 + nt * 2))) + (0)) = wd0;
                        *(reinterpret_cast<unsigned int*>(qc8 + (off1_f + (long long)(8 + nt * 2))) + (0)) = wd1;
                    }
                } else {
                    if (is_k == 1) {
                        *(reinterpret_cast<unsigned int*>(kc8 + (off0_f + (long long)(nt * 2))) + (0)) = wd0;
                        *(reinterpret_cast<unsigned int*>(kc8 + (off1_f + (long long)(nt * 2))) + (0)) = wd1;
                    } else {
                        *(reinterpret_cast<unsigned int*>(qc8 + (off0_f + (long long)(nt * 2))) + (0)) = wd0;
                        *(reinterpret_cast<unsigned int*>(qc8 + (off1_f + (long long)(nt * 2))) + (0)) = wd1;
                    }
                    if (is_k == 1) {
                        *(reinterpret_cast<unsigned int*>(kc8 + (off0_f + (long long)(8 + nt * 2))) + (0)) = wh0;
                        *(reinterpret_cast<unsigned int*>(kc8 + (off1_f + (long long)(8 + nt * 2))) + (0)) = wh1;
                    } else {
                        *(reinterpret_cast<unsigned int*>(qc8 + (off0_f + (long long)(8 + nt * 2))) + (0)) = wh0;
                        *(reinterpret_cast<unsigned int*>(qc8 + (off1_f + (long long)(8 + nt * 2))) + (0)) = wh1;
                    }
                }
            }
        }
    }
}

} // extern "C"
