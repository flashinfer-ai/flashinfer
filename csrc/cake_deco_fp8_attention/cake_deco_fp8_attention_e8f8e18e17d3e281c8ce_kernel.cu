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

#define LAUNCH_MIN_BLOCKS 1

#include <math_constants.h>

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_e8f8e18e17d3e281c8ce(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, float* __restrict__ mean_k, float* __restrict__ B_rot, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h)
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
    float* g_smem = reinterpret_cast<float*>(smem_raw + 0);
    const int g_addr = smem + 0;
    float* x_smem = reinterpret_cast<float*>(smem_raw + 65536);
    const int x_addr = smem + 65536;
    float* b_smem = reinterpret_cast<float*>(smem_raw + 65536);
    const int b_addr = smem + 65536;
    float* y_smem = reinterpret_cast<float*>(smem_raw + 82432);
    const int y_addr = smem + 82432;
    float* s_smem = reinterpret_cast<float*>(smem_raw + 99328);
    const int s_addr = smem + 99328;
    float* red_smem = reinterpret_cast<float*>(smem_raw + 103552);
    const int red_addr = smem + 103552;

    // === Task calls (declaration order) ===
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int bh_kv = bid;
    int batch = bh_kv / num_kv_heads;
    int h_kv = bh_kv % num_kv_heads;
    int group = num_q_heads / num_kv_heads;
    int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
    int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
    int kv_start = ((is_varlen != 0) ? cu_seqlens_kv[batch] : 0);
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - kv_start : seqlen_kv);
    int sub = tid & 7;
    int trow = tid >> 3;
    int col_e = sub * 16;
    float sgn_hi = (((105 >> sub & 1) == 1) ? -1.0f : 1.0f);
    int tr = tid >> 4;
    int tc = tid & 15;
    alignas(8) float mk[16];
    #pragma unroll
    for (int quad = 0; quad < 4; quad++) {
        alignas(8) float mload[4];
        {
            float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e + quad * 4) + 0);
            mload[0 + 0] = _v4.x;
            mload[0 + 1] = _v4.y;
            mload[0 + 2] = _v4.z;
            mload[0 + 3] = _v4.w;
        }
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            mk[quad * 4 + e] = mload[e];
        }
    }
    int q_batch_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + col_e;
    int k_batch_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + col_e;
    #pragma unroll 1
    for (int is_k = 0; is_k < 2; is_k++) {
        int s_len = ((is_k == 1) ? s_kv : s_q);
        int h_base = ((is_k == 1) ? h_kv : h_kv * group);
        int h_cnt = ((is_k == 1) ? 1 : group);
        int stride_s = ((is_k == 1) ? k_stride_s : q_stride_s);
        int stride_h = ((is_k == 1) ? k_stride_h : q_stride_h);
        int base_off = ((is_k == 1) ? k_batch_base : q_batch_base);
        long long tot_rows = (long long)s_len * (long long)h_cnt;
        int n_s = ((tot_rows < 64ll) ? (int)tot_rows : 64);
        alignas(8) float g_acc[64];
        alignas(8) float tmp[16];
        alignas(8) float row_buf[16];
        alignas(8) float a_reg[8];
        alignas(8) float b_reg[8];
        #pragma unroll
        for (int z = 0; z < 64; z++) {
            g_acc[z] = 0.0f;
        }
        #pragma unroll 1
        for (int ps = 0; ps < 2; ps++) {
            int r_idx = ps * 32 + trow;
            int valid = ((r_idx < n_s) ? 1 : 0);
            long long lin = ((valid == 1) ? (long long)r_idx * tot_rows / (long long)n_s : 0ll);
            int gh = h_base + (int)(lin % (long long)h_cnt);
            int tok = (int)(lin / (long long)h_cnt);
            alignas(8) float vload[16];
            if (valid == 1) {
                if (is_k == 1) {
                    {
                        const uint4* _vptr_1 = reinterpret_cast<const uint4*>(K + (base_off + gh * stride_h + tok * stride_s) + 0);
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
                        float _sub_2;
                        asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_2) : "f"(vload[e_1]), "f"(mk[e_1]));
                        row_buf[e_1] = _sub_2;
                    }
                } else {
                    {
                        const uint4* _vptr_3 = reinterpret_cast<const uint4*>(Q + (base_off + gh * stride_h + tok * stride_s) + 0);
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
                    for (int e_2 = 0; e_2 < 16; e_2++) {
                        row_buf[e_2] = vload[e_2];
                    }
                }
            } else {
                #pragma unroll
                for (int e_3 = 0; e_3 < 16; e_3++) {
                    row_buf[e_3] = 0.0f;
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
            for (int e_4 = 0; e_4 < 16; e_4++) {
                x_smem[r_idx * 128 + col_e + e_4] = ((valid == 1) ? row_buf[e_4] : 0.0f);
            }
        }
        __syncthreads();
        #pragma unroll 4
        for (int t = 0; t < 64; t++) {
            int row_off = t * 128;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                a_reg[i] = x_smem[row_off + tr + 16 * i];
                b_reg[i] = x_smem[row_off + tc + 16 * i];
            }
            #pragma unroll
            for (int i_1 = 0; i_1 < 8; i_1++) {
                float ai = a_reg[i_1];
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    g_acc[8 * i_1 + j] = __fmaf_rn(ai, b_reg[j], g_acc[8 * i_1 + j]);
                }
            }
        }
        __syncthreads();
        if (tr == tc) {
            float dsum = 0.0f;
            #pragma unroll
            for (int i_2 = 0; i_2 < 8; i_2++) {
                dsum = dsum + g_acc[8 * i_2 + i_2];
            }
            red_smem[tr] = dsum;
        }
        __syncthreads();
        float tr_tot = 0.0f;
        #pragma unroll
        for (int i_3 = 0; i_3 < 16; i_3++) {
            tr_tot = tr_tot + red_smem[i_3];
        }
        float inv_tr = __fdiv_rn(1.0f, fmaxf(tr_tot, 1e-12f));
        #pragma unroll
        for (int i_4 = 0; i_4 < 8; i_4++) {
            int gr = (tr + 16 * i_4) * 128;
            #pragma unroll
            for (int j_1 = 0; j_1 < 8; j_1++) {
                int gc = gr + tc + 16 * j_1;
                if (is_k == 1) {
                    g_smem[gc] = __fmaf_rn(g_acc[8 * i_4 + j_1], inv_tr, g_smem[gc]);
                } else {
                    g_smem[gc] = g_acc[8 * i_4 + j_1] * inv_tr;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int bp = 0; bp < 16; bp++) {
        int lin_b = tid + bp * 256;
        int row_h = lin_b / 32;
        int col_j = lin_b % 32;
        int mask = row_h & (col_j * 5 + 3 & 127);
        int par = mask ^ mask >> 4;
        par = par ^ par >> 2;
        par = par ^ par >> 1;
        b_smem[row_h * 33 + col_j] = (((par & 1) == 1) ? -0.088388346f : 0.088388346f);
    }
    __syncthreads();
    #pragma unroll 1
    for (int it = 0; it < 3; it++) {
        if (it < 2) {
            alignas(8) float y_acc[16];
            #pragma unroll
            for (int z_1 = 0; z_1 < 16; z_1++) {
                y_acc[z_1] = 0.0f;
            }
            #pragma unroll 4
            for (int kk = 0; kk < 128; kk++) {
                alignas(8) float av[8];
                alignas(8) float bv[2];
                #pragma unroll
                for (int i_5 = 0; i_5 < 8; i_5++) {
                    av[i_5] = g_smem[(tr + 16 * i_5) * 128 + kk];
                }
                #pragma unroll
                for (int j_2 = 0; j_2 < 2; j_2++) {
                    bv[j_2] = b_smem[kk * 33 + tc + 16 * j_2];
                }
                #pragma unroll
                for (int i_6 = 0; i_6 < 8; i_6++) {
                    float ai_1 = av[i_6];
                    #pragma unroll
                    for (int j_3 = 0; j_3 < 2; j_3++) {
                        y_acc[i_6 * 2 + j_3] = __fmaf_rn(ai_1, bv[j_3], y_acc[i_6 * 2 + j_3]);
                    }
                }
            }
            #pragma unroll
            for (int i_7 = 0; i_7 < 8; i_7++) {
                int yr = (tr + 16 * i_7) * 33;
                #pragma unroll
                for (int j_4 = 0; j_4 < 2; j_4++) {
                    y_smem[yr + tc + 16 * j_4] = y_acc[i_7 * 2 + j_4];
                }
            }
        } else {
            #pragma unroll 1
            for (int bp_1 = 0; bp_1 < 16; bp_1++) {
                int lin_b_1 = tid + bp_1 * 256;
                int row_h_1 = lin_b_1 / 32;
                int col_j_1 = lin_b_1 % 32;
                y_smem[row_h_1 * 33 + col_j_1] = b_smem[row_h_1 * 33 + col_j_1];
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int sp = 0; sp < 4; sp++) {
            int idx_s = tid + sp * 256;
            int si = idx_s / 32;
            int sj = idx_s % 32;
            if (si >= sj) {
                float acc_s = 0.0f;
                #pragma unroll 4
                for (int dd = 0; dd < 128; dd++) {
                    acc_s = __fmaf_rn(y_smem[dd * 33 + si], y_smem[dd * 33 + sj], acc_s);
                }
                s_smem[si * 33 + sj] = acc_s;
            }
        }
        __syncthreads();
        if (warp == 0) {
            alignas(8) float s_row[32];
            #pragma unroll
            for (int j_5 = 0; j_5 < 32; j_5++) {
                s_row[j_5] = ((lane < 32 && j_5 <= lane) ? s_smem[lane * 33 + j_5] : 0.0f);
            }
            float s_diag_self = ((lane < 32) ? s_smem[lane * 33 + lane] : 0.0f);
            float s_diag0 = __shfl_sync(0xFFFFFFFF, s_diag_self, 0);
            #pragma unroll
            for (int k_1 = 0; k_1 < 32; k_1++) {
                float piv = __shfl_sync(0xFFFFFFFF, s_row[k_1], k_1);
                int valid_k = ((piv > 1e-14f && piv > s_diag0 * 1e-10f) ? 1 : 0);
                float _rsqrt_4 = rsqrtf(piv);
                float inv_d = ((valid_k == 1) ? _rsqrt_4 : 0.0f);
                float l_ik = ((lane >= k_1 && lane < 32 && valid_k == 1) ? s_row[k_1] * inv_d : 0.0f);
                if (lane < 32) {
                    s_smem[lane * 33 + k_1] = l_ik;
                }
                if (lane == k_1) {
                    red_smem[k_1] = inv_d;
                }
                #pragma unroll
                for (int j_6 = 0; j_6 < 32; j_6++) {
                    if (j_6 > k_1) {
                        float l_jk = __shfl_sync(0xFFFFFFFF, l_ik, j_6);
                        if (lane >= j_6 && lane < 32) {
                            s_row[j_6] = __fmaf_rn(-l_ik, l_jk, s_row[j_6]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (tid < 128) {
            int y_row_off = tid * 33;
            #pragma unroll 1
            for (int j_7 = 0; j_7 < 32; j_7++) {
                float val = y_smem[y_row_off + j_7];
                int l_off = j_7 * 33;
                #pragma unroll 4
                for (int kk_1 = 0; kk_1 < j_7; kk_1++) {
                    val = __fmaf_rn(-s_smem[l_off + kk_1], b_smem[y_row_off + kk_1], val);
                }
                b_smem[y_row_off + j_7] = val * red_smem[j_7];
            }
        }
        __syncthreads();
    }
    int out_head = bh_kv * 128 * 32;
    #pragma unroll 1
    for (int bp_2 = 0; bp_2 < 16; bp_2++) {
        int lin_b_2 = tid + bp_2 * 256;
        int row_h_2 = lin_b_2 / 32;
        int col_j_2 = lin_b_2 % 32;
        *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_2)) + (0)) = b_smem[row_h_2 * 33 + col_j_2];
    }
}

} // extern "C"
