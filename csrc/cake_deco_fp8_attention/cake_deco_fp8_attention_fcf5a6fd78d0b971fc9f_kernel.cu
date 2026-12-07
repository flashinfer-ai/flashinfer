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
kernel_cake_deco_fp8_attention_fcf5a6fd78d0b971fc9f(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, float* __restrict__ mean_k, float* __restrict__ B_rot, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h)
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
    float* x_smem = reinterpret_cast<float*>(smem_raw + 16384);
    const int x_addr = smem + 16384;
    float* b_smem = reinterpret_cast<float*>(smem_raw + 16384);
    const int b_addr = smem + 16384;
    float* y_smem = reinterpret_cast<float*>(smem_raw + 24832);
    const int y_addr = smem + 24832;
    float* red_smem = reinterpret_cast<float*>(smem_raw + 33024);
    const int red_addr = smem + 33024;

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
    int col_e = sub * 8;
    float sgn_hi = (((105 >> sub & 1) == 1) ? -1.0f : 1.0f);
    int tr = tid >> 4;
    int tc = tid & 15;
    alignas(8) float mk[8];
    for (int quad = 0; quad < 2; quad++) {
        alignas(8) float mload[4];
        {
            float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 64 + col_e + quad * 4) + 0);
            mload[0 + 0] = _v4.x;
            mload[0 + 1] = _v4.y;
            mload[0 + 2] = _v4.z;
            mload[0 + 3] = _v4.w;
        }
        for (int e = 0; e < 4; e++) {
            mk[quad * 4 + e] = mload[e];
        }
    }
    alignas(8) float g_acc[16];
    alignas(8) float tmp[8];
    alignas(8) float row_buf[8];
    alignas(8) float a_reg[4];
    alignas(8) float b_reg[4];
    int q_batch_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + col_e;
    int k_batch_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + col_e;
    long long tot_rows = (long long)s_q * (long long)group;
    int n_s = ((tot_rows < 256ll) ? (int)tot_rows : 256);
    g_acc[0] = 0.0f;
    g_acc[1] = 0.0f;
    g_acc[2] = 0.0f;
    g_acc[3] = 0.0f;
    g_acc[4] = 0.0f;
    g_acc[5] = 0.0f;
    g_acc[6] = 0.0f;
    g_acc[7] = 0.0f;
    g_acc[8] = 0.0f;
    g_acc[9] = 0.0f;
    g_acc[10] = 0.0f;
    g_acc[11] = 0.0f;
    g_acc[12] = 0.0f;
    g_acc[13] = 0.0f;
    g_acc[14] = 0.0f;
    g_acc[15] = 0.0f;
    for (int ch = 0; ch < 4; ch++) {
        for (int ps = 0; ps < 2; ps++) {
            int r_idx = ch * 64 + ps * 32 + trow;
            int valid = ((r_idx < n_s) ? 1 : 0);
            long long lin = ((valid == 1) ? (long long)r_idx * tot_rows / (long long)n_s : 0ll);
            int gh = h_kv * group + (int)(lin % (long long)group);
            int tok = (int)(lin / (long long)group);
            alignas(8) float vload[8];
            if (valid == 1) {
                {
                    const uint4* _vptr_1 = reinterpret_cast<const uint4*>(Q + (q_batch_base + gh * q_stride_h + tok * q_stride_s) + 0);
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
                row_buf[0] = vload[0];
                row_buf[1] = vload[1];
                row_buf[2] = vload[2];
                row_buf[3] = vload[3];
                row_buf[4] = vload[4];
                row_buf[5] = vload[5];
                row_buf[6] = vload[6];
                row_buf[7] = vload[7];
            } else {
                row_buf[0] = 0.0f;
                row_buf[1] = 0.0f;
                row_buf[2] = 0.0f;
                row_buf[3] = 0.0f;
                row_buf[4] = 0.0f;
                row_buf[5] = 0.0f;
                row_buf[6] = 0.0f;
                row_buf[7] = 0.0f;
            }
            row_buf[0] = row_buf[0] * (sgn_hi * 0.125f);
            row_buf[1] = row_buf[1] * (sgn_hi * -0.125f);
            row_buf[2] = row_buf[2] * (sgn_hi * 0.125f);
            row_buf[3] = row_buf[3] * (sgn_hi * 0.125f);
            row_buf[4] = row_buf[4] * (sgn_hi * -0.125f);
            row_buf[5] = row_buf[5] * (sgn_hi * 0.125f);
            row_buf[6] = row_buf[6] * (sgn_hi * -0.125f);
            row_buf[7] = row_buf[7] * (sgn_hi * -0.125f);
            tmp[0] = row_buf[0] + row_buf[1];
            tmp[1] = row_buf[0] - row_buf[1];
            tmp[2] = row_buf[2] + row_buf[3];
            tmp[3] = row_buf[2] - row_buf[3];
            tmp[4] = row_buf[4] + row_buf[5];
            tmp[5] = row_buf[4] - row_buf[5];
            tmp[6] = row_buf[6] + row_buf[7];
            tmp[7] = row_buf[6] - row_buf[7];
            row_buf[0] = tmp[0];
            row_buf[1] = tmp[1];
            row_buf[2] = tmp[2];
            row_buf[3] = tmp[3];
            row_buf[4] = tmp[4];
            row_buf[5] = tmp[5];
            row_buf[6] = tmp[6];
            row_buf[7] = tmp[7];
            tmp[0] = row_buf[0] + row_buf[2];
            tmp[1] = row_buf[1] + row_buf[3];
            tmp[2] = row_buf[0] - row_buf[2];
            tmp[3] = row_buf[1] - row_buf[3];
            tmp[4] = row_buf[4] + row_buf[6];
            tmp[5] = row_buf[5] + row_buf[7];
            tmp[6] = row_buf[4] - row_buf[6];
            tmp[7] = row_buf[5] - row_buf[7];
            row_buf[0] = tmp[0];
            row_buf[1] = tmp[1];
            row_buf[2] = tmp[2];
            row_buf[3] = tmp[3];
            row_buf[4] = tmp[4];
            row_buf[5] = tmp[5];
            row_buf[6] = tmp[6];
            row_buf[7] = tmp[7];
            tmp[0] = row_buf[0] + row_buf[4];
            tmp[1] = row_buf[1] + row_buf[5];
            tmp[2] = row_buf[2] + row_buf[6];
            tmp[3] = row_buf[3] + row_buf[7];
            tmp[4] = row_buf[0] - row_buf[4];
            tmp[5] = row_buf[1] - row_buf[5];
            tmp[6] = row_buf[2] - row_buf[6];
            tmp[7] = row_buf[3] - row_buf[7];
            row_buf[0] = tmp[0];
            row_buf[1] = tmp[1];
            row_buf[2] = tmp[2];
            row_buf[3] = tmp[3];
            row_buf[4] = tmp[4];
            row_buf[5] = tmp[5];
            row_buf[6] = tmp[6];
            row_buf[7] = tmp[7];
            float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
            tmp[0] = _shfl_xor_sync_2;
            float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
            tmp[1] = _shfl_xor_sync_3;
            float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
            tmp[2] = _shfl_xor_sync_4;
            float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
            tmp[3] = _shfl_xor_sync_5;
            float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
            tmp[4] = _shfl_xor_sync_6;
            float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
            tmp[5] = _shfl_xor_sync_7;
            float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
            tmp[6] = _shfl_xor_sync_8;
            float _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
            tmp[7] = _shfl_xor_sync_9;
            row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
            tmp[0] = _shfl_xor_sync_10;
            float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
            tmp[1] = _shfl_xor_sync_11;
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
            tmp[2] = _shfl_xor_sync_12;
            float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
            tmp[3] = _shfl_xor_sync_13;
            float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
            tmp[4] = _shfl_xor_sync_14;
            float _shfl_xor_sync_15 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
            tmp[5] = _shfl_xor_sync_15;
            float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
            tmp[6] = _shfl_xor_sync_16;
            float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
            tmp[7] = _shfl_xor_sync_17;
            row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
            tmp[0] = _shfl_xor_sync_18;
            float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
            tmp[1] = _shfl_xor_sync_19;
            float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
            tmp[2] = _shfl_xor_sync_20;
            float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
            tmp[3] = _shfl_xor_sync_21;
            float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
            tmp[4] = _shfl_xor_sync_22;
            float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
            tmp[5] = _shfl_xor_sync_23;
            float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
            tmp[6] = _shfl_xor_sync_24;
            float _shfl_xor_sync_25 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
            tmp[7] = _shfl_xor_sync_25;
            row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            x_smem[(ps * 32 + trow) * 64 + col_e] = ((valid == 1) ? row_buf[0] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 1] = ((valid == 1) ? row_buf[1] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 2] = ((valid == 1) ? row_buf[2] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 3] = ((valid == 1) ? row_buf[3] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 4] = ((valid == 1) ? row_buf[4] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 5] = ((valid == 1) ? row_buf[5] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 6] = ((valid == 1) ? row_buf[6] : 0.0f);
            x_smem[(ps * 32 + trow) * 64 + col_e + 7] = ((valid == 1) ? row_buf[7] : 0.0f);
        }
        __syncthreads();
        #pragma unroll 4
        for (int t = 0; t < 64; t++) {
            int row_off = t * 64;
            a_reg[0] = x_smem[row_off + tr];
            b_reg[0] = x_smem[row_off + tc];
            a_reg[1] = x_smem[row_off + tr + 16];
            b_reg[1] = x_smem[row_off + tc + 16];
            a_reg[2] = x_smem[row_off + tr + 32];
            b_reg[2] = x_smem[row_off + tc + 32];
            a_reg[3] = x_smem[row_off + tr + 48];
            b_reg[3] = x_smem[row_off + tc + 48];
            float ai_0 = a_reg[0];
            g_acc[0] = __fmaf_rn(ai_0, b_reg[0], g_acc[0]);
            g_acc[1] = __fmaf_rn(ai_0, b_reg[1], g_acc[1]);
            g_acc[2] = __fmaf_rn(ai_0, b_reg[2], g_acc[2]);
            g_acc[3] = __fmaf_rn(ai_0, b_reg[3], g_acc[3]);
            float ai_1 = a_reg[1];
            g_acc[4] = __fmaf_rn(ai_1, b_reg[0], g_acc[4]);
            g_acc[5] = __fmaf_rn(ai_1, b_reg[1], g_acc[5]);
            g_acc[6] = __fmaf_rn(ai_1, b_reg[2], g_acc[6]);
            g_acc[7] = __fmaf_rn(ai_1, b_reg[3], g_acc[7]);
            float ai_2 = a_reg[2];
            g_acc[8] = __fmaf_rn(ai_2, b_reg[0], g_acc[8]);
            g_acc[9] = __fmaf_rn(ai_2, b_reg[1], g_acc[9]);
            g_acc[10] = __fmaf_rn(ai_2, b_reg[2], g_acc[10]);
            g_acc[11] = __fmaf_rn(ai_2, b_reg[3], g_acc[11]);
            float ai_3 = a_reg[3];
            g_acc[12] = __fmaf_rn(ai_3, b_reg[0], g_acc[12]);
            g_acc[13] = __fmaf_rn(ai_3, b_reg[1], g_acc[13]);
            g_acc[14] = __fmaf_rn(ai_3, b_reg[2], g_acc[14]);
            g_acc[15] = __fmaf_rn(ai_3, b_reg[3], g_acc[15]);
        }
        __syncthreads();
    }
    if (tr == tc) {
        float dsum = 0.0f;
        dsum = dsum + g_acc[0];
        dsum = dsum + g_acc[5];
        dsum = dsum + g_acc[10];
        dsum = dsum + g_acc[15];
        red_smem[tr] = dsum;
    }
    __syncthreads();
    float tr_tot = 0.0f;
    tr_tot = tr_tot + red_smem[0];
    tr_tot = tr_tot + red_smem[1];
    tr_tot = tr_tot + red_smem[2];
    tr_tot = tr_tot + red_smem[3];
    tr_tot = tr_tot + red_smem[4];
    tr_tot = tr_tot + red_smem[5];
    tr_tot = tr_tot + red_smem[6];
    tr_tot = tr_tot + red_smem[7];
    tr_tot = tr_tot + red_smem[8];
    tr_tot = tr_tot + red_smem[9];
    tr_tot = tr_tot + red_smem[10];
    tr_tot = tr_tot + red_smem[11];
    tr_tot = tr_tot + red_smem[12];
    tr_tot = tr_tot + red_smem[13];
    tr_tot = tr_tot + red_smem[14];
    tr_tot = tr_tot + red_smem[15];
    float inv_tr = __fdiv_rn(1.0f, fmaxf(tr_tot, 1e-12f));
    int gr_0 = tr * 64;
    int gc_0 = gr_0 + tc;
    g_smem[gc_0] = g_acc[0] * inv_tr;
    int gc_1 = gr_0 + tc + 16;
    g_smem[gc_1] = g_acc[1] * inv_tr;
    int gc_2 = gr_0 + tc + 32;
    g_smem[gc_2] = g_acc[2] * inv_tr;
    int gc_3 = gr_0 + tc + 48;
    g_smem[gc_3] = g_acc[3] * inv_tr;
    int gr_1 = (tr + 16) * 64;
    int gc_4 = gr_1 + tc;
    g_smem[gc_4] = g_acc[4] * inv_tr;
    int gc_5 = gr_1 + tc + 16;
    g_smem[gc_5] = g_acc[5] * inv_tr;
    int gc_6 = gr_1 + tc + 32;
    g_smem[gc_6] = g_acc[6] * inv_tr;
    int gc_7 = gr_1 + tc + 48;
    g_smem[gc_7] = g_acc[7] * inv_tr;
    int gr_2 = (tr + 32) * 64;
    int gc_8 = gr_2 + tc;
    g_smem[gc_8] = g_acc[8] * inv_tr;
    int gc_9 = gr_2 + tc + 16;
    g_smem[gc_9] = g_acc[9] * inv_tr;
    int gc_10 = gr_2 + tc + 32;
    g_smem[gc_10] = g_acc[10] * inv_tr;
    int gc_11 = gr_2 + tc + 48;
    g_smem[gc_11] = g_acc[11] * inv_tr;
    int gr_3 = (tr + 48) * 64;
    int gc_12 = gr_3 + tc;
    g_smem[gc_12] = g_acc[12] * inv_tr;
    int gc_13 = gr_3 + tc + 16;
    g_smem[gc_13] = g_acc[13] * inv_tr;
    int gc_14 = gr_3 + tc + 32;
    g_smem[gc_14] = g_acc[14] * inv_tr;
    int gc_15 = gr_3 + tc + 48;
    g_smem[gc_15] = g_acc[15] * inv_tr;
    __syncthreads();
    long long tot_rows_0 = (long long)s_kv * 1ll;
    int n_s_0 = ((tot_rows_0 < 256ll) ? (int)tot_rows_0 : 256);
    g_acc[0] = 0.0f;
    g_acc[1] = 0.0f;
    g_acc[2] = 0.0f;
    g_acc[3] = 0.0f;
    g_acc[4] = 0.0f;
    g_acc[5] = 0.0f;
    g_acc[6] = 0.0f;
    g_acc[7] = 0.0f;
    g_acc[8] = 0.0f;
    g_acc[9] = 0.0f;
    g_acc[10] = 0.0f;
    g_acc[11] = 0.0f;
    g_acc[12] = 0.0f;
    g_acc[13] = 0.0f;
    g_acc[14] = 0.0f;
    g_acc[15] = 0.0f;
    for (int ch_1 = 0; ch_1 < 4; ch_1++) {
        for (int ps_1 = 0; ps_1 < 2; ps_1++) {
            int r_idx_1 = ch_1 * 64 + ps_1 * 32 + trow;
            int valid_1 = ((r_idx_1 < n_s_0) ? 1 : 0);
            long long lin_1 = ((valid_1 == 1) ? (long long)r_idx_1 * tot_rows_0 / (long long)n_s_0 : 0ll);
            int gh_1 = h_kv + (int)(lin_1 % 1ll);
            int tok_1 = (int)(lin_1 / 1ll);
            alignas(8) float vload_1[8];
            if (valid_1 == 1) {
                {
                    const uint4* _vptr_26 = reinterpret_cast<const uint4*>(K + (k_batch_base + gh_1 * k_stride_h + tok_1 * k_stride_s) + 0);
                    uint4 _vld_26[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_26[_blk] = _vptr_26[_blk];
                        uint32_t* _vpairs_26 = reinterpret_cast<uint32_t*>(&_vld_26[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&vload_1[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_26[_pair]) << 16);
                            (&vload_1[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_26[_pair]) & 0xffff0000u);
                        }
                    }
                }
                float _sub_27;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_27) : "f"(vload_1[0]), "f"(mk[0]));
                row_buf[0] = _sub_27;
                float _sub_28;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_28) : "f"(vload_1[1]), "f"(mk[1]));
                row_buf[1] = _sub_28;
                float _sub_29;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_29) : "f"(vload_1[2]), "f"(mk[2]));
                row_buf[2] = _sub_29;
                float _sub_30;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_30) : "f"(vload_1[3]), "f"(mk[3]));
                row_buf[3] = _sub_30;
                float _sub_31;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_31) : "f"(vload_1[4]), "f"(mk[4]));
                row_buf[4] = _sub_31;
                float _sub_32;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_32) : "f"(vload_1[5]), "f"(mk[5]));
                row_buf[5] = _sub_32;
                float _sub_33;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_33) : "f"(vload_1[6]), "f"(mk[6]));
                row_buf[6] = _sub_33;
                float _sub_34;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_34) : "f"(vload_1[7]), "f"(mk[7]));
                row_buf[7] = _sub_34;
            } else {
                row_buf[0] = 0.0f;
                row_buf[1] = 0.0f;
                row_buf[2] = 0.0f;
                row_buf[3] = 0.0f;
                row_buf[4] = 0.0f;
                row_buf[5] = 0.0f;
                row_buf[6] = 0.0f;
                row_buf[7] = 0.0f;
            }
            row_buf[0] = row_buf[0] * (sgn_hi * 0.125f);
            row_buf[1] = row_buf[1] * (sgn_hi * -0.125f);
            row_buf[2] = row_buf[2] * (sgn_hi * 0.125f);
            row_buf[3] = row_buf[3] * (sgn_hi * 0.125f);
            row_buf[4] = row_buf[4] * (sgn_hi * -0.125f);
            row_buf[5] = row_buf[5] * (sgn_hi * 0.125f);
            row_buf[6] = row_buf[6] * (sgn_hi * -0.125f);
            row_buf[7] = row_buf[7] * (sgn_hi * -0.125f);
            tmp[0] = row_buf[0] + row_buf[1];
            tmp[1] = row_buf[0] - row_buf[1];
            tmp[2] = row_buf[2] + row_buf[3];
            tmp[3] = row_buf[2] - row_buf[3];
            tmp[4] = row_buf[4] + row_buf[5];
            tmp[5] = row_buf[4] - row_buf[5];
            tmp[6] = row_buf[6] + row_buf[7];
            tmp[7] = row_buf[6] - row_buf[7];
            row_buf[0] = tmp[0];
            row_buf[1] = tmp[1];
            row_buf[2] = tmp[2];
            row_buf[3] = tmp[3];
            row_buf[4] = tmp[4];
            row_buf[5] = tmp[5];
            row_buf[6] = tmp[6];
            row_buf[7] = tmp[7];
            tmp[0] = row_buf[0] + row_buf[2];
            tmp[1] = row_buf[1] + row_buf[3];
            tmp[2] = row_buf[0] - row_buf[2];
            tmp[3] = row_buf[1] - row_buf[3];
            tmp[4] = row_buf[4] + row_buf[6];
            tmp[5] = row_buf[5] + row_buf[7];
            tmp[6] = row_buf[4] - row_buf[6];
            tmp[7] = row_buf[5] - row_buf[7];
            row_buf[0] = tmp[0];
            row_buf[1] = tmp[1];
            row_buf[2] = tmp[2];
            row_buf[3] = tmp[3];
            row_buf[4] = tmp[4];
            row_buf[5] = tmp[5];
            row_buf[6] = tmp[6];
            row_buf[7] = tmp[7];
            tmp[0] = row_buf[0] + row_buf[4];
            tmp[1] = row_buf[1] + row_buf[5];
            tmp[2] = row_buf[2] + row_buf[6];
            tmp[3] = row_buf[3] + row_buf[7];
            tmp[4] = row_buf[0] - row_buf[4];
            tmp[5] = row_buf[1] - row_buf[5];
            tmp[6] = row_buf[2] - row_buf[6];
            tmp[7] = row_buf[3] - row_buf[7];
            row_buf[0] = tmp[0];
            row_buf[1] = tmp[1];
            row_buf[2] = tmp[2];
            row_buf[3] = tmp[3];
            row_buf[4] = tmp[4];
            row_buf[5] = tmp[5];
            row_buf[6] = tmp[6];
            row_buf[7] = tmp[7];
            float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
            tmp[0] = _shfl_xor_sync_35;
            float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
            tmp[1] = _shfl_xor_sync_36;
            float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
            tmp[2] = _shfl_xor_sync_37;
            float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
            tmp[3] = _shfl_xor_sync_38;
            float _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
            tmp[4] = _shfl_xor_sync_39;
            float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
            tmp[5] = _shfl_xor_sync_40;
            float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
            tmp[6] = _shfl_xor_sync_41;
            float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
            tmp[7] = _shfl_xor_sync_42;
            row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
            tmp[0] = _shfl_xor_sync_43;
            float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
            tmp[1] = _shfl_xor_sync_44;
            float _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
            tmp[2] = _shfl_xor_sync_45;
            float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
            tmp[3] = _shfl_xor_sync_46;
            float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
            tmp[4] = _shfl_xor_sync_47;
            float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
            tmp[5] = _shfl_xor_sync_48;
            float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
            tmp[6] = _shfl_xor_sync_49;
            float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
            tmp[7] = _shfl_xor_sync_50;
            row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
            tmp[0] = _shfl_xor_sync_51;
            float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
            tmp[1] = _shfl_xor_sync_52;
            float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
            tmp[2] = _shfl_xor_sync_53;
            float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
            tmp[3] = _shfl_xor_sync_54;
            float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
            tmp[4] = _shfl_xor_sync_55;
            float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
            tmp[5] = _shfl_xor_sync_56;
            float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
            tmp[6] = _shfl_xor_sync_57;
            float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
            tmp[7] = _shfl_xor_sync_58;
            row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e] = ((valid_1 == 1) ? row_buf[0] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 1] = ((valid_1 == 1) ? row_buf[1] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 2] = ((valid_1 == 1) ? row_buf[2] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 3] = ((valid_1 == 1) ? row_buf[3] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 4] = ((valid_1 == 1) ? row_buf[4] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 5] = ((valid_1 == 1) ? row_buf[5] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 6] = ((valid_1 == 1) ? row_buf[6] : 0.0f);
            x_smem[(ps_1 * 32 + trow) * 64 + col_e + 7] = ((valid_1 == 1) ? row_buf[7] : 0.0f);
        }
        __syncthreads();
        #pragma unroll 4
        for (int t_1 = 0; t_1 < 64; t_1++) {
            int row_off_1 = t_1 * 64;
            a_reg[0] = x_smem[row_off_1 + tr];
            b_reg[0] = x_smem[row_off_1 + tc];
            a_reg[1] = x_smem[row_off_1 + tr + 16];
            b_reg[1] = x_smem[row_off_1 + tc + 16];
            a_reg[2] = x_smem[row_off_1 + tr + 32];
            b_reg[2] = x_smem[row_off_1 + tc + 32];
            a_reg[3] = x_smem[row_off_1 + tr + 48];
            b_reg[3] = x_smem[row_off_1 + tc + 48];
            float ai_4 = a_reg[0];
            g_acc[0] = __fmaf_rn(ai_4, b_reg[0], g_acc[0]);
            g_acc[1] = __fmaf_rn(ai_4, b_reg[1], g_acc[1]);
            g_acc[2] = __fmaf_rn(ai_4, b_reg[2], g_acc[2]);
            g_acc[3] = __fmaf_rn(ai_4, b_reg[3], g_acc[3]);
            float ai_5 = a_reg[1];
            g_acc[4] = __fmaf_rn(ai_5, b_reg[0], g_acc[4]);
            g_acc[5] = __fmaf_rn(ai_5, b_reg[1], g_acc[5]);
            g_acc[6] = __fmaf_rn(ai_5, b_reg[2], g_acc[6]);
            g_acc[7] = __fmaf_rn(ai_5, b_reg[3], g_acc[7]);
            float ai_6 = a_reg[2];
            g_acc[8] = __fmaf_rn(ai_6, b_reg[0], g_acc[8]);
            g_acc[9] = __fmaf_rn(ai_6, b_reg[1], g_acc[9]);
            g_acc[10] = __fmaf_rn(ai_6, b_reg[2], g_acc[10]);
            g_acc[11] = __fmaf_rn(ai_6, b_reg[3], g_acc[11]);
            float ai_7 = a_reg[3];
            g_acc[12] = __fmaf_rn(ai_7, b_reg[0], g_acc[12]);
            g_acc[13] = __fmaf_rn(ai_7, b_reg[1], g_acc[13]);
            g_acc[14] = __fmaf_rn(ai_7, b_reg[2], g_acc[14]);
            g_acc[15] = __fmaf_rn(ai_7, b_reg[3], g_acc[15]);
        }
        __syncthreads();
    }
    if (tr == tc) {
        float dsum_1 = 0.0f;
        dsum_1 = dsum_1 + g_acc[0];
        dsum_1 = dsum_1 + g_acc[5];
        dsum_1 = dsum_1 + g_acc[10];
        dsum_1 = dsum_1 + g_acc[15];
        red_smem[tr] = dsum_1;
    }
    __syncthreads();
    float tr_tot_0 = 0.0f;
    tr_tot_0 = tr_tot_0 + red_smem[0];
    tr_tot_0 = tr_tot_0 + red_smem[1];
    tr_tot_0 = tr_tot_0 + red_smem[2];
    tr_tot_0 = tr_tot_0 + red_smem[3];
    tr_tot_0 = tr_tot_0 + red_smem[4];
    tr_tot_0 = tr_tot_0 + red_smem[5];
    tr_tot_0 = tr_tot_0 + red_smem[6];
    tr_tot_0 = tr_tot_0 + red_smem[7];
    tr_tot_0 = tr_tot_0 + red_smem[8];
    tr_tot_0 = tr_tot_0 + red_smem[9];
    tr_tot_0 = tr_tot_0 + red_smem[10];
    tr_tot_0 = tr_tot_0 + red_smem[11];
    tr_tot_0 = tr_tot_0 + red_smem[12];
    tr_tot_0 = tr_tot_0 + red_smem[13];
    tr_tot_0 = tr_tot_0 + red_smem[14];
    tr_tot_0 = tr_tot_0 + red_smem[15];
    float inv_tr_0 = __fdiv_rn(1.0f, fmaxf(tr_tot_0, 1e-12f));
    int gr_4 = tr * 64;
    int gc_16 = gr_4 + tc;
    g_smem[gc_16] = __fmaf_rn(g_acc[0], inv_tr_0, g_smem[gc_16]);
    int gc_17 = gr_4 + tc + 16;
    g_smem[gc_17] = __fmaf_rn(g_acc[1], inv_tr_0, g_smem[gc_17]);
    int gc_18 = gr_4 + tc + 32;
    g_smem[gc_18] = __fmaf_rn(g_acc[2], inv_tr_0, g_smem[gc_18]);
    int gc_19 = gr_4 + tc + 48;
    g_smem[gc_19] = __fmaf_rn(g_acc[3], inv_tr_0, g_smem[gc_19]);
    int gr_5 = (tr + 16) * 64;
    int gc_20 = gr_5 + tc;
    g_smem[gc_20] = __fmaf_rn(g_acc[4], inv_tr_0, g_smem[gc_20]);
    int gc_21 = gr_5 + tc + 16;
    g_smem[gc_21] = __fmaf_rn(g_acc[5], inv_tr_0, g_smem[gc_21]);
    int gc_22 = gr_5 + tc + 32;
    g_smem[gc_22] = __fmaf_rn(g_acc[6], inv_tr_0, g_smem[gc_22]);
    int gc_23 = gr_5 + tc + 48;
    g_smem[gc_23] = __fmaf_rn(g_acc[7], inv_tr_0, g_smem[gc_23]);
    int gr_6 = (tr + 32) * 64;
    int gc_24 = gr_6 + tc;
    g_smem[gc_24] = __fmaf_rn(g_acc[8], inv_tr_0, g_smem[gc_24]);
    int gc_25 = gr_6 + tc + 16;
    g_smem[gc_25] = __fmaf_rn(g_acc[9], inv_tr_0, g_smem[gc_25]);
    int gc_26 = gr_6 + tc + 32;
    g_smem[gc_26] = __fmaf_rn(g_acc[10], inv_tr_0, g_smem[gc_26]);
    int gc_27 = gr_6 + tc + 48;
    g_smem[gc_27] = __fmaf_rn(g_acc[11], inv_tr_0, g_smem[gc_27]);
    int gr_7 = (tr + 48) * 64;
    int gc_28 = gr_7 + tc;
    g_smem[gc_28] = __fmaf_rn(g_acc[12], inv_tr_0, g_smem[gc_28]);
    int gc_29 = gr_7 + tc + 16;
    g_smem[gc_29] = __fmaf_rn(g_acc[13], inv_tr_0, g_smem[gc_29]);
    int gc_30 = gr_7 + tc + 32;
    g_smem[gc_30] = __fmaf_rn(g_acc[14], inv_tr_0, g_smem[gc_30]);
    int gc_31 = gr_7 + tc + 48;
    g_smem[gc_31] = __fmaf_rn(g_acc[15], inv_tr_0, g_smem[gc_31]);
    __syncthreads();
    int row_h = tid >> 1;
    int half = tid & 1;
    if (row_h < 64) {
        int col_j_0 = half * 16;
        int mask_0 = row_h & (col_j_0 * 5 + 3 & 63);
        int par_0 = mask_0 ^ mask_0 >> 4;
        par_0 = par_0 ^ par_0 >> 2;
        par_0 = par_0 ^ par_0 >> 1;
        b_smem[row_h * 33 + col_j_0] = (((par_0 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_1 = half * 16 + 1;
        int mask_1 = row_h & (col_j_1 * 5 + 3 & 63);
        int par_1 = mask_1 ^ mask_1 >> 4;
        par_1 = par_1 ^ par_1 >> 2;
        par_1 = par_1 ^ par_1 >> 1;
        b_smem[row_h * 33 + col_j_1] = (((par_1 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_2 = half * 16 + 2;
        int mask_2 = row_h & (col_j_2 * 5 + 3 & 63);
        int par_2 = mask_2 ^ mask_2 >> 4;
        par_2 = par_2 ^ par_2 >> 2;
        par_2 = par_2 ^ par_2 >> 1;
        b_smem[row_h * 33 + col_j_2] = (((par_2 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_3 = half * 16 + 3;
        int mask_3 = row_h & (col_j_3 * 5 + 3 & 63);
        int par_3 = mask_3 ^ mask_3 >> 4;
        par_3 = par_3 ^ par_3 >> 2;
        par_3 = par_3 ^ par_3 >> 1;
        b_smem[row_h * 33 + col_j_3] = (((par_3 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_4 = half * 16 + 4;
        int mask_4 = row_h & (col_j_4 * 5 + 3 & 63);
        int par_4 = mask_4 ^ mask_4 >> 4;
        par_4 = par_4 ^ par_4 >> 2;
        par_4 = par_4 ^ par_4 >> 1;
        b_smem[row_h * 33 + col_j_4] = (((par_4 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_5 = half * 16 + 5;
        int mask_5 = row_h & (col_j_5 * 5 + 3 & 63);
        int par_5 = mask_5 ^ mask_5 >> 4;
        par_5 = par_5 ^ par_5 >> 2;
        par_5 = par_5 ^ par_5 >> 1;
        b_smem[row_h * 33 + col_j_5] = (((par_5 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_6 = half * 16 + 6;
        int mask_6 = row_h & (col_j_6 * 5 + 3 & 63);
        int par_6 = mask_6 ^ mask_6 >> 4;
        par_6 = par_6 ^ par_6 >> 2;
        par_6 = par_6 ^ par_6 >> 1;
        b_smem[row_h * 33 + col_j_6] = (((par_6 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_7 = half * 16 + 7;
        int mask_7 = row_h & (col_j_7 * 5 + 3 & 63);
        int par_7 = mask_7 ^ mask_7 >> 4;
        par_7 = par_7 ^ par_7 >> 2;
        par_7 = par_7 ^ par_7 >> 1;
        b_smem[row_h * 33 + col_j_7] = (((par_7 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_8 = half * 16 + 8;
        int mask_8 = row_h & (col_j_8 * 5 + 3 & 63);
        int par_8 = mask_8 ^ mask_8 >> 4;
        par_8 = par_8 ^ par_8 >> 2;
        par_8 = par_8 ^ par_8 >> 1;
        b_smem[row_h * 33 + col_j_8] = (((par_8 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_9 = half * 16 + 9;
        int mask_9 = row_h & (col_j_9 * 5 + 3 & 63);
        int par_9 = mask_9 ^ mask_9 >> 4;
        par_9 = par_9 ^ par_9 >> 2;
        par_9 = par_9 ^ par_9 >> 1;
        b_smem[row_h * 33 + col_j_9] = (((par_9 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_10 = half * 16 + 10;
        int mask_10 = row_h & (col_j_10 * 5 + 3 & 63);
        int par_10 = mask_10 ^ mask_10 >> 4;
        par_10 = par_10 ^ par_10 >> 2;
        par_10 = par_10 ^ par_10 >> 1;
        b_smem[row_h * 33 + col_j_10] = (((par_10 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_11 = half * 16 + 11;
        int mask_11 = row_h & (col_j_11 * 5 + 3 & 63);
        int par_11 = mask_11 ^ mask_11 >> 4;
        par_11 = par_11 ^ par_11 >> 2;
        par_11 = par_11 ^ par_11 >> 1;
        b_smem[row_h * 33 + col_j_11] = (((par_11 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_12 = half * 16 + 12;
        int mask_12 = row_h & (col_j_12 * 5 + 3 & 63);
        int par_12 = mask_12 ^ mask_12 >> 4;
        par_12 = par_12 ^ par_12 >> 2;
        par_12 = par_12 ^ par_12 >> 1;
        b_smem[row_h * 33 + col_j_12] = (((par_12 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_13 = half * 16 + 13;
        int mask_13 = row_h & (col_j_13 * 5 + 3 & 63);
        int par_13 = mask_13 ^ mask_13 >> 4;
        par_13 = par_13 ^ par_13 >> 2;
        par_13 = par_13 ^ par_13 >> 1;
        b_smem[row_h * 33 + col_j_13] = (((par_13 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_14 = half * 16 + 14;
        int mask_14 = row_h & (col_j_14 * 5 + 3 & 63);
        int par_14 = mask_14 ^ mask_14 >> 4;
        par_14 = par_14 ^ par_14 >> 2;
        par_14 = par_14 ^ par_14 >> 1;
        b_smem[row_h * 33 + col_j_14] = (((par_14 & 1) == 1) ? -0.125f : 0.125f);
        int col_j_15 = half * 16 + 15;
        int mask_15 = row_h & (col_j_15 * 5 + 3 & 63);
        int par_15 = mask_15 ^ mask_15 >> 4;
        par_15 = par_15 ^ par_15 >> 2;
        par_15 = par_15 ^ par_15 >> 1;
        b_smem[row_h * 33 + col_j_15] = (((par_15 & 1) == 1) ? -0.125f : 0.125f);
    }
    __syncthreads();
    alignas(8) float y_acc[16];
    for (int it = 0; it < 5; it++) {
        if (row_h < 64) {
            y_acc[0] = 0.0f;
            y_acc[1] = 0.0f;
            y_acc[2] = 0.0f;
            y_acc[3] = 0.0f;
            y_acc[4] = 0.0f;
            y_acc[5] = 0.0f;
            y_acc[6] = 0.0f;
            y_acc[7] = 0.0f;
            y_acc[8] = 0.0f;
            y_acc[9] = 0.0f;
            y_acc[10] = 0.0f;
            y_acc[11] = 0.0f;
            y_acc[12] = 0.0f;
            y_acc[13] = 0.0f;
            y_acc[14] = 0.0f;
            y_acc[15] = 0.0f;
            #pragma unroll 4
            for (int k_idx = 0; k_idx < 64; k_idx++) {
                float gv = g_smem[row_h * 64 + k_idx];
                int b_row_off = k_idx * 33 + half * 16;
                y_acc[0] = __fmaf_rn(gv, b_smem[b_row_off], y_acc[0]);
                y_acc[1] = __fmaf_rn(gv, b_smem[b_row_off + 1], y_acc[1]);
                y_acc[2] = __fmaf_rn(gv, b_smem[b_row_off + 2], y_acc[2]);
                y_acc[3] = __fmaf_rn(gv, b_smem[b_row_off + 3], y_acc[3]);
                y_acc[4] = __fmaf_rn(gv, b_smem[b_row_off + 4], y_acc[4]);
                y_acc[5] = __fmaf_rn(gv, b_smem[b_row_off + 5], y_acc[5]);
                y_acc[6] = __fmaf_rn(gv, b_smem[b_row_off + 6], y_acc[6]);
                y_acc[7] = __fmaf_rn(gv, b_smem[b_row_off + 7], y_acc[7]);
                y_acc[8] = __fmaf_rn(gv, b_smem[b_row_off + 8], y_acc[8]);
                y_acc[9] = __fmaf_rn(gv, b_smem[b_row_off + 9], y_acc[9]);
                y_acc[10] = __fmaf_rn(gv, b_smem[b_row_off + 10], y_acc[10]);
                y_acc[11] = __fmaf_rn(gv, b_smem[b_row_off + 11], y_acc[11]);
                y_acc[12] = __fmaf_rn(gv, b_smem[b_row_off + 12], y_acc[12]);
                y_acc[13] = __fmaf_rn(gv, b_smem[b_row_off + 13], y_acc[13]);
                y_acc[14] = __fmaf_rn(gv, b_smem[b_row_off + 14], y_acc[14]);
                y_acc[15] = __fmaf_rn(gv, b_smem[b_row_off + 15], y_acc[15]);
            }
            y_smem[row_h * 32 + half * 16] = y_acc[0];
            y_smem[row_h * 32 + half * 16 + 1] = y_acc[1];
            y_smem[row_h * 32 + half * 16 + 2] = y_acc[2];
            y_smem[row_h * 32 + half * 16 + 3] = y_acc[3];
            y_smem[row_h * 32 + half * 16 + 4] = y_acc[4];
            y_smem[row_h * 32 + half * 16 + 5] = y_acc[5];
            y_smem[row_h * 32 + half * 16 + 6] = y_acc[6];
            y_smem[row_h * 32 + half * 16 + 7] = y_acc[7];
            y_smem[row_h * 32 + half * 16 + 8] = y_acc[8];
            y_smem[row_h * 32 + half * 16 + 9] = y_acc[9];
            y_smem[row_h * 32 + half * 16 + 10] = y_acc[10];
            y_smem[row_h * 32 + half * 16 + 11] = y_acc[11];
            y_smem[row_h * 32 + half * 16 + 12] = y_acc[12];
            y_smem[row_h * 32 + half * 16 + 13] = y_acc[13];
            y_smem[row_h * 32 + half * 16 + 14] = y_acc[14];
            y_smem[row_h * 32 + half * 16 + 15] = y_acc[15];
        }
        __syncthreads();
        for (int c = 0; c < 32; c++) {
            if (tid < 64) {
                red_smem[128 + tid] = y_smem[tid * 32 + c];
            }
            __syncthreads();
            if (c > 0) {
                for (int rep = 0; rep < 2; rep++) {
                    int p_0 = warp;
                    float acc_p_0 = 0.0f;
                    if (p_0 < c) {
                        int ri_0 = lane;
                        acc_p_0 = __fmaf_rn(b_smem[ri_0 * 33 + p_0], red_smem[128 + ri_0], acc_p_0);
                        int ri_1 = lane + 32;
                        acc_p_0 = __fmaf_rn(b_smem[ri_1 * 33 + p_0], red_smem[128 + ri_1], acc_p_0);
                    }
                    float r = acc_p_0;
                    float _shfl_xor_sync_59 = __shfl_xor_sync(0xFFFFFFFF, r, 16);
                    r = r + _shfl_xor_sync_59;
                    float _shfl_xor_sync_60 = __shfl_xor_sync(0xFFFFFFFF, r, 8);
                    r = r + _shfl_xor_sync_60;
                    float _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, r, 4);
                    r = r + _shfl_xor_sync_61;
                    float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, r, 2);
                    r = r + _shfl_xor_sync_62;
                    float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, r, 1);
                    r = r + _shfl_xor_sync_63;
                    float wsum_0 = r;
                    if (p_0 < c && lane == 0) {
                        red_smem[p_0] = wsum_0;
                    }
                    int p_1 = warp + 8;
                    float acc_p_1 = 0.0f;
                    if (p_1 < c) {
                        int ri_2 = lane;
                        acc_p_1 = __fmaf_rn(b_smem[ri_2 * 33 + p_1], red_smem[128 + ri_2], acc_p_1);
                        int ri_3 = lane + 32;
                        acc_p_1 = __fmaf_rn(b_smem[ri_3 * 33 + p_1], red_smem[128 + ri_3], acc_p_1);
                    }
                    float r_0 = acc_p_1;
                    float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, r_0, 16);
                    r_0 = r_0 + _shfl_xor_sync_64;
                    float _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, r_0, 8);
                    r_0 = r_0 + _shfl_xor_sync_65;
                    float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, r_0, 4);
                    r_0 = r_0 + _shfl_xor_sync_66;
                    float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, r_0, 2);
                    r_0 = r_0 + _shfl_xor_sync_67;
                    float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, r_0, 1);
                    r_0 = r_0 + _shfl_xor_sync_68;
                    float wsum_1 = r_0;
                    if (p_1 < c && lane == 0) {
                        red_smem[p_1] = wsum_1;
                    }
                    int p_2 = warp + 16;
                    float acc_p_2 = 0.0f;
                    if (p_2 < c) {
                        int ri_4 = lane;
                        acc_p_2 = __fmaf_rn(b_smem[ri_4 * 33 + p_2], red_smem[128 + ri_4], acc_p_2);
                        int ri_5 = lane + 32;
                        acc_p_2 = __fmaf_rn(b_smem[ri_5 * 33 + p_2], red_smem[128 + ri_5], acc_p_2);
                    }
                    float r_1 = acc_p_2;
                    float _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, r_1, 16);
                    r_1 = r_1 + _shfl_xor_sync_69;
                    float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, r_1, 8);
                    r_1 = r_1 + _shfl_xor_sync_70;
                    float _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, r_1, 4);
                    r_1 = r_1 + _shfl_xor_sync_71;
                    float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, r_1, 2);
                    r_1 = r_1 + _shfl_xor_sync_72;
                    float _shfl_xor_sync_73 = __shfl_xor_sync(0xFFFFFFFF, r_1, 1);
                    r_1 = r_1 + _shfl_xor_sync_73;
                    float wsum_2 = r_1;
                    if (p_2 < c && lane == 0) {
                        red_smem[p_2] = wsum_2;
                    }
                    int p_3 = warp + 24;
                    float acc_p_3 = 0.0f;
                    if (p_3 < c) {
                        int ri_6 = lane;
                        acc_p_3 = __fmaf_rn(b_smem[ri_6 * 33 + p_3], red_smem[128 + ri_6], acc_p_3);
                        int ri_7 = lane + 32;
                        acc_p_3 = __fmaf_rn(b_smem[ri_7 * 33 + p_3], red_smem[128 + ri_7], acc_p_3);
                    }
                    float r_2 = acc_p_3;
                    float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, r_2, 16);
                    r_2 = r_2 + _shfl_xor_sync_74;
                    float _shfl_xor_sync_75 = __shfl_xor_sync(0xFFFFFFFF, r_2, 8);
                    r_2 = r_2 + _shfl_xor_sync_75;
                    float _shfl_xor_sync_76 = __shfl_xor_sync(0xFFFFFFFF, r_2, 4);
                    r_2 = r_2 + _shfl_xor_sync_76;
                    float _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, r_2, 2);
                    r_2 = r_2 + _shfl_xor_sync_77;
                    float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, r_2, 1);
                    r_2 = r_2 + _shfl_xor_sync_78;
                    float wsum_3 = r_2;
                    if (p_3 < c && lane == 0) {
                        red_smem[p_3] = wsum_3;
                    }
                    __syncthreads();
                    if (tid < 64) {
                        float vv = red_smem[128 + tid];
                        for (int p = 0; p < c; p++) {
                            vv = __fmaf_rn(-red_smem[p], b_smem[tid * 33 + p], vv);
                        }
                        red_smem[128 + tid] = vv;
                    }
                    __syncthreads();
                }
            }
            float n2_acc = 0.0f;
            float rv_0 = red_smem[128 + lane];
            n2_acc = __fmaf_rn(rv_0, rv_0, n2_acc);
            float rv_1 = red_smem[128 + lane + 32];
            n2_acc = __fmaf_rn(rv_1, rv_1, n2_acc);
            float r_3 = n2_acc;
            float _shfl_xor_sync_79 = __shfl_xor_sync(0xFFFFFFFF, r_3, 16);
            r_3 = r_3 + _shfl_xor_sync_79;
            float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, r_3, 8);
            r_3 = r_3 + _shfl_xor_sync_80;
            float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, r_3, 4);
            r_3 = r_3 + _shfl_xor_sync_81;
            float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, r_3, 2);
            r_3 = r_3 + _shfl_xor_sync_82;
            float _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, r_3, 1);
            r_3 = r_3 + _shfl_xor_sync_83;
            float tot_n2 = r_3;
            float _rsqrt_84 = rsqrtf(tot_n2);
            float inv_n = ((tot_n2 > 1e-14f) ? _rsqrt_84 : 0.0f);
            if (tid < 64) {
                b_smem[tid * 33 + c] = red_smem[128 + tid] * inv_n;
            }
            __syncthreads();
        }
    }
    int out_head = bh_kv * 64 * 32;
    if (row_h < 64) {
        int col_j_16 = half * 16;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_16)) + (0)) = b_smem[row_h * 33 + col_j_16];
        int col_j_17 = half * 16 + 1;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_17)) + (0)) = b_smem[row_h * 33 + col_j_17];
        int col_j_18 = half * 16 + 2;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_18)) + (0)) = b_smem[row_h * 33 + col_j_18];
        int col_j_19 = half * 16 + 3;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_19)) + (0)) = b_smem[row_h * 33 + col_j_19];
        int col_j_20 = half * 16 + 4;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_20)) + (0)) = b_smem[row_h * 33 + col_j_20];
        int col_j_21 = half * 16 + 5;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_21)) + (0)) = b_smem[row_h * 33 + col_j_21];
        int col_j_22 = half * 16 + 6;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_22)) + (0)) = b_smem[row_h * 33 + col_j_22];
        int col_j_23 = half * 16 + 7;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_23)) + (0)) = b_smem[row_h * 33 + col_j_23];
        int col_j_24 = half * 16 + 8;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_24)) + (0)) = b_smem[row_h * 33 + col_j_24];
        int col_j_25 = half * 16 + 9;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_25)) + (0)) = b_smem[row_h * 33 + col_j_25];
        int col_j_26 = half * 16 + 10;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_26)) + (0)) = b_smem[row_h * 33 + col_j_26];
        int col_j_27 = half * 16 + 11;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_27)) + (0)) = b_smem[row_h * 33 + col_j_27];
        int col_j_28 = half * 16 + 12;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_28)) + (0)) = b_smem[row_h * 33 + col_j_28];
        int col_j_29 = half * 16 + 13;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_29)) + (0)) = b_smem[row_h * 33 + col_j_29];
        int col_j_30 = half * 16 + 14;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_30)) + (0)) = b_smem[row_h * 33 + col_j_30];
        int col_j_31 = half * 16 + 15;
        *(reinterpret_cast<float*>(B_rot + (out_head + row_h * 32 + col_j_31)) + (0)) = b_smem[row_h * 33 + col_j_31];
    }
}

} // extern "C"
