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
kernel_cake_deco_fp8_attention_2b72f5d85fe3f402ff35(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, float* __restrict__ mean_k, float* __restrict__ B_rot, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h)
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
    float* y_smem = reinterpret_cast<float*>(smem_raw + 20736);
    const int y_addr = smem + 20736;
    float* s_smem = reinterpret_cast<float*>(smem_raw + 25088);
    const int s_addr = smem + 25088;
    float* red_smem = reinterpret_cast<float*>(smem_raw + 32768);
    const int red_addr = smem + 32768;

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
    alignas(8) float mload_0[4];
    {
        float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 64 + col_e) + 0);
        mload_0[0 + 0] = _v4.x;
        mload_0[0 + 1] = _v4.y;
        mload_0[0 + 2] = _v4.z;
        mload_0[0 + 3] = _v4.w;
    }
    mk[0] = mload_0[0];
    mk[1] = mload_0[1];
    mk[2] = mload_0[2];
    mk[3] = mload_0[3];
    alignas(8) float mload_1[4];
    {
        float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 64 + col_e + 4) + 0);
        mload_1[0 + 0] = _v4.x;
        mload_1[0 + 1] = _v4.y;
        mload_1[0 + 2] = _v4.z;
        mload_1[0 + 3] = _v4.w;
    }
    mk[4] = mload_1[0];
    mk[5] = mload_1[1];
    mk[6] = mload_1[2];
    mk[7] = mload_1[3];
    int q_batch_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + col_e;
    int k_batch_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + col_e;
    long long tot_rows = (long long)s_q * (long long)group;
    int n_s = ((tot_rows < 64ll) ? (int)tot_rows : 64);
    alignas(8) float g_acc[16];
    alignas(8) float tmp[8];
    alignas(8) float row_buf[8];
    alignas(8) float a_reg[4];
    alignas(8) float b_reg[4];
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
    for (int ch = 0; ch < 1; ch++) {
        int r_idx_0 = ch * 64 + trow;
        int valid_0 = ((r_idx_0 < n_s) ? 1 : 0);
        long long lin_0 = ((valid_0 == 1) ? (long long)r_idx_0 * tot_rows / (long long)n_s : 0ll);
        int gh_0 = h_kv * group + (int)(lin_0 % (long long)group);
        int tok_0 = (int)(lin_0 / (long long)group);
        alignas(8) float vload_0[8];
        if (valid_0 == 1) {
            {
                const uint4* _vptr_2 = reinterpret_cast<const uint4*>(Q + (q_batch_base + gh_0 * q_stride_h + tok_0 * q_stride_s) + 0);
                uint4 _vld_2[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_2[_blk] = _vptr_2[_blk];
                    uint32_t* _vpairs_2 = reinterpret_cast<uint32_t*>(&_vld_2[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_0[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) << 16);
                        (&vload_0[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) & 0xffff0000u);
                    }
                }
            }
            row_buf[0] = vload_0[0];
            row_buf[1] = vload_0[1];
            row_buf[2] = vload_0[2];
            row_buf[3] = vload_0[3];
            row_buf[4] = vload_0[4];
            row_buf[5] = vload_0[5];
            row_buf[6] = vload_0[6];
            row_buf[7] = vload_0[7];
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
        float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
        tmp[0] = _shfl_xor_sync_3;
        float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
        tmp[1] = _shfl_xor_sync_4;
        float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
        tmp[2] = _shfl_xor_sync_5;
        float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
        tmp[3] = _shfl_xor_sync_6;
        float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
        tmp[4] = _shfl_xor_sync_7;
        float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
        tmp[5] = _shfl_xor_sync_8;
        float _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
        tmp[6] = _shfl_xor_sync_9;
        float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
        tmp[7] = _shfl_xor_sync_10;
        row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
        tmp[0] = _shfl_xor_sync_11;
        float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
        tmp[1] = _shfl_xor_sync_12;
        float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
        tmp[2] = _shfl_xor_sync_13;
        float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
        tmp[3] = _shfl_xor_sync_14;
        float _shfl_xor_sync_15 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
        tmp[4] = _shfl_xor_sync_15;
        float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
        tmp[5] = _shfl_xor_sync_16;
        float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
        tmp[6] = _shfl_xor_sync_17;
        float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
        tmp[7] = _shfl_xor_sync_18;
        row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
        tmp[0] = _shfl_xor_sync_19;
        float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
        tmp[1] = _shfl_xor_sync_20;
        float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
        tmp[2] = _shfl_xor_sync_21;
        float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
        tmp[3] = _shfl_xor_sync_22;
        float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
        tmp[4] = _shfl_xor_sync_23;
        float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
        tmp[5] = _shfl_xor_sync_24;
        float _shfl_xor_sync_25 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
        tmp[6] = _shfl_xor_sync_25;
        float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
        tmp[7] = _shfl_xor_sync_26;
        row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        x_smem[trow * 64 + col_e] = ((valid_0 == 1) ? row_buf[0] : 0.0f);
        x_smem[trow * 64 + col_e + 1] = ((valid_0 == 1) ? row_buf[1] : 0.0f);
        x_smem[trow * 64 + col_e + 2] = ((valid_0 == 1) ? row_buf[2] : 0.0f);
        x_smem[trow * 64 + col_e + 3] = ((valid_0 == 1) ? row_buf[3] : 0.0f);
        x_smem[trow * 64 + col_e + 4] = ((valid_0 == 1) ? row_buf[4] : 0.0f);
        x_smem[trow * 64 + col_e + 5] = ((valid_0 == 1) ? row_buf[5] : 0.0f);
        x_smem[trow * 64 + col_e + 6] = ((valid_0 == 1) ? row_buf[6] : 0.0f);
        x_smem[trow * 64 + col_e + 7] = ((valid_0 == 1) ? row_buf[7] : 0.0f);
        int r_idx_1 = ch * 64 + 32 + trow;
        int valid_1 = ((r_idx_1 < n_s) ? 1 : 0);
        long long lin_1 = ((valid_1 == 1) ? (long long)r_idx_1 * tot_rows / (long long)n_s : 0ll);
        int gh_1 = h_kv * group + (int)(lin_1 % (long long)group);
        int tok_1 = (int)(lin_1 / (long long)group);
        alignas(8) float vload_1[8];
        if (valid_1 == 1) {
            {
                const uint4* _vptr_27 = reinterpret_cast<const uint4*>(Q + (q_batch_base + gh_1 * q_stride_h + tok_1 * q_stride_s) + 0);
                uint4 _vld_27[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_27[_blk] = _vptr_27[_blk];
                    uint32_t* _vpairs_27 = reinterpret_cast<uint32_t*>(&_vld_27[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_1[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_27[_pair]) << 16);
                        (&vload_1[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_27[_pair]) & 0xffff0000u);
                    }
                }
            }
            row_buf[0] = vload_1[0];
            row_buf[1] = vload_1[1];
            row_buf[2] = vload_1[2];
            row_buf[3] = vload_1[3];
            row_buf[4] = vload_1[4];
            row_buf[5] = vload_1[5];
            row_buf[6] = vload_1[6];
            row_buf[7] = vload_1[7];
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
        float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
        tmp[0] = _shfl_xor_sync_28;
        float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
        tmp[1] = _shfl_xor_sync_29;
        float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
        tmp[2] = _shfl_xor_sync_30;
        float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
        tmp[3] = _shfl_xor_sync_31;
        float _shfl_xor_sync_32 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
        tmp[4] = _shfl_xor_sync_32;
        float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
        tmp[5] = _shfl_xor_sync_33;
        float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
        tmp[6] = _shfl_xor_sync_34;
        float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
        tmp[7] = _shfl_xor_sync_35;
        row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
        tmp[0] = _shfl_xor_sync_36;
        float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
        tmp[1] = _shfl_xor_sync_37;
        float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
        tmp[2] = _shfl_xor_sync_38;
        float _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
        tmp[3] = _shfl_xor_sync_39;
        float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
        tmp[4] = _shfl_xor_sync_40;
        float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
        tmp[5] = _shfl_xor_sync_41;
        float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
        tmp[6] = _shfl_xor_sync_42;
        float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
        tmp[7] = _shfl_xor_sync_43;
        row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
        tmp[0] = _shfl_xor_sync_44;
        float _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
        tmp[1] = _shfl_xor_sync_45;
        float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
        tmp[2] = _shfl_xor_sync_46;
        float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
        tmp[3] = _shfl_xor_sync_47;
        float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
        tmp[4] = _shfl_xor_sync_48;
        float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
        tmp[5] = _shfl_xor_sync_49;
        float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
        tmp[6] = _shfl_xor_sync_50;
        float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
        tmp[7] = _shfl_xor_sync_51;
        row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        x_smem[(32 + trow) * 64 + col_e] = ((valid_1 == 1) ? row_buf[0] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 1] = ((valid_1 == 1) ? row_buf[1] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 2] = ((valid_1 == 1) ? row_buf[2] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 3] = ((valid_1 == 1) ? row_buf[3] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 4] = ((valid_1 == 1) ? row_buf[4] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 5] = ((valid_1 == 1) ? row_buf[5] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 6] = ((valid_1 == 1) ? row_buf[6] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 7] = ((valid_1 == 1) ? row_buf[7] : 0.0f);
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
    int n_s_0 = ((tot_rows_0 < 64ll) ? (int)tot_rows_0 : 64);
    alignas(8) float g_acc_0[16];
    alignas(8) float tmp_0[8];
    alignas(8) float row_buf_0[8];
    alignas(8) float a_reg_0[4];
    alignas(8) float b_reg_0[4];
    g_acc_0[0] = 0.0f;
    g_acc_0[1] = 0.0f;
    g_acc_0[2] = 0.0f;
    g_acc_0[3] = 0.0f;
    g_acc_0[4] = 0.0f;
    g_acc_0[5] = 0.0f;
    g_acc_0[6] = 0.0f;
    g_acc_0[7] = 0.0f;
    g_acc_0[8] = 0.0f;
    g_acc_0[9] = 0.0f;
    g_acc_0[10] = 0.0f;
    g_acc_0[11] = 0.0f;
    g_acc_0[12] = 0.0f;
    g_acc_0[13] = 0.0f;
    g_acc_0[14] = 0.0f;
    g_acc_0[15] = 0.0f;
    for (int ch_1 = 0; ch_1 < 1; ch_1++) {
        int r_idx_2 = ch_1 * 64 + trow;
        int valid_2 = ((r_idx_2 < n_s_0) ? 1 : 0);
        long long lin_2 = ((valid_2 == 1) ? (long long)r_idx_2 * tot_rows_0 / (long long)n_s_0 : 0ll);
        int gh_2 = h_kv + (int)(lin_2 % 1ll);
        int tok_2 = (int)(lin_2 / 1ll);
        alignas(8) float vload_2[8];
        if (valid_2 == 1) {
            {
                const uint4* _vptr_52 = reinterpret_cast<const uint4*>(K + (k_batch_base + gh_2 * k_stride_h + tok_2 * k_stride_s) + 0);
                uint4 _vld_52[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_52[_blk] = _vptr_52[_blk];
                    uint32_t* _vpairs_52 = reinterpret_cast<uint32_t*>(&_vld_52[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_2[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_52[_pair]) << 16);
                        (&vload_2[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_52[_pair]) & 0xffff0000u);
                    }
                }
            }
            float _sub_53;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_53) : "f"(vload_2[0]), "f"(mk[0]));
            row_buf_0[0] = _sub_53;
            float _sub_54;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_54) : "f"(vload_2[1]), "f"(mk[1]));
            row_buf_0[1] = _sub_54;
            float _sub_55;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_55) : "f"(vload_2[2]), "f"(mk[2]));
            row_buf_0[2] = _sub_55;
            float _sub_56;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_56) : "f"(vload_2[3]), "f"(mk[3]));
            row_buf_0[3] = _sub_56;
            float _sub_57;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_57) : "f"(vload_2[4]), "f"(mk[4]));
            row_buf_0[4] = _sub_57;
            float _sub_58;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_58) : "f"(vload_2[5]), "f"(mk[5]));
            row_buf_0[5] = _sub_58;
            float _sub_59;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_59) : "f"(vload_2[6]), "f"(mk[6]));
            row_buf_0[6] = _sub_59;
            float _sub_60;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_60) : "f"(vload_2[7]), "f"(mk[7]));
            row_buf_0[7] = _sub_60;
        } else {
            row_buf_0[0] = 0.0f;
            row_buf_0[1] = 0.0f;
            row_buf_0[2] = 0.0f;
            row_buf_0[3] = 0.0f;
            row_buf_0[4] = 0.0f;
            row_buf_0[5] = 0.0f;
            row_buf_0[6] = 0.0f;
            row_buf_0[7] = 0.0f;
        }
        row_buf_0[0] = row_buf_0[0] * (sgn_hi * 0.125f);
        row_buf_0[1] = row_buf_0[1] * (sgn_hi * -0.125f);
        row_buf_0[2] = row_buf_0[2] * (sgn_hi * 0.125f);
        row_buf_0[3] = row_buf_0[3] * (sgn_hi * 0.125f);
        row_buf_0[4] = row_buf_0[4] * (sgn_hi * -0.125f);
        row_buf_0[5] = row_buf_0[5] * (sgn_hi * 0.125f);
        row_buf_0[6] = row_buf_0[6] * (sgn_hi * -0.125f);
        row_buf_0[7] = row_buf_0[7] * (sgn_hi * -0.125f);
        tmp_0[0] = row_buf_0[0] + row_buf_0[1];
        tmp_0[1] = row_buf_0[0] - row_buf_0[1];
        tmp_0[2] = row_buf_0[2] + row_buf_0[3];
        tmp_0[3] = row_buf_0[2] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[5];
        tmp_0[5] = row_buf_0[4] - row_buf_0[5];
        tmp_0[6] = row_buf_0[6] + row_buf_0[7];
        tmp_0[7] = row_buf_0[6] - row_buf_0[7];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        tmp_0[0] = row_buf_0[0] + row_buf_0[2];
        tmp_0[1] = row_buf_0[1] + row_buf_0[3];
        tmp_0[2] = row_buf_0[0] - row_buf_0[2];
        tmp_0[3] = row_buf_0[1] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[6];
        tmp_0[5] = row_buf_0[5] + row_buf_0[7];
        tmp_0[6] = row_buf_0[4] - row_buf_0[6];
        tmp_0[7] = row_buf_0[5] - row_buf_0[7];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        tmp_0[0] = row_buf_0[0] + row_buf_0[4];
        tmp_0[1] = row_buf_0[1] + row_buf_0[5];
        tmp_0[2] = row_buf_0[2] + row_buf_0[6];
        tmp_0[3] = row_buf_0[3] + row_buf_0[7];
        tmp_0[4] = row_buf_0[0] - row_buf_0[4];
        tmp_0[5] = row_buf_0[1] - row_buf_0[5];
        tmp_0[6] = row_buf_0[2] - row_buf_0[6];
        tmp_0[7] = row_buf_0[3] - row_buf_0[7];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        float _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 1);
        tmp_0[0] = _shfl_xor_sync_61;
        float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 1);
        tmp_0[1] = _shfl_xor_sync_62;
        float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 1);
        tmp_0[2] = _shfl_xor_sync_63;
        float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 1);
        tmp_0[3] = _shfl_xor_sync_64;
        float _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 1);
        tmp_0[4] = _shfl_xor_sync_65;
        float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 1);
        tmp_0[5] = _shfl_xor_sync_66;
        float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 1);
        tmp_0[6] = _shfl_xor_sync_67;
        float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 1);
        tmp_0[7] = _shfl_xor_sync_68;
        row_buf_0[0] = (((sub & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        float _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 2);
        tmp_0[0] = _shfl_xor_sync_69;
        float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 2);
        tmp_0[1] = _shfl_xor_sync_70;
        float _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 2);
        tmp_0[2] = _shfl_xor_sync_71;
        float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 2);
        tmp_0[3] = _shfl_xor_sync_72;
        float _shfl_xor_sync_73 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 2);
        tmp_0[4] = _shfl_xor_sync_73;
        float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 2);
        tmp_0[5] = _shfl_xor_sync_74;
        float _shfl_xor_sync_75 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 2);
        tmp_0[6] = _shfl_xor_sync_75;
        float _shfl_xor_sync_76 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 2);
        tmp_0[7] = _shfl_xor_sync_76;
        row_buf_0[0] = (((sub >> 1 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 1 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 1 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 1 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 1 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 1 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 1 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 1 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        float _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 4);
        tmp_0[0] = _shfl_xor_sync_77;
        float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 4);
        tmp_0[1] = _shfl_xor_sync_78;
        float _shfl_xor_sync_79 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 4);
        tmp_0[2] = _shfl_xor_sync_79;
        float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 4);
        tmp_0[3] = _shfl_xor_sync_80;
        float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 4);
        tmp_0[4] = _shfl_xor_sync_81;
        float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 4);
        tmp_0[5] = _shfl_xor_sync_82;
        float _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 4);
        tmp_0[6] = _shfl_xor_sync_83;
        float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 4);
        tmp_0[7] = _shfl_xor_sync_84;
        row_buf_0[0] = (((sub >> 2 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 2 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 2 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 2 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 2 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 2 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 2 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 2 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        x_smem[trow * 64 + col_e] = ((valid_2 == 1) ? row_buf_0[0] : 0.0f);
        x_smem[trow * 64 + col_e + 1] = ((valid_2 == 1) ? row_buf_0[1] : 0.0f);
        x_smem[trow * 64 + col_e + 2] = ((valid_2 == 1) ? row_buf_0[2] : 0.0f);
        x_smem[trow * 64 + col_e + 3] = ((valid_2 == 1) ? row_buf_0[3] : 0.0f);
        x_smem[trow * 64 + col_e + 4] = ((valid_2 == 1) ? row_buf_0[4] : 0.0f);
        x_smem[trow * 64 + col_e + 5] = ((valid_2 == 1) ? row_buf_0[5] : 0.0f);
        x_smem[trow * 64 + col_e + 6] = ((valid_2 == 1) ? row_buf_0[6] : 0.0f);
        x_smem[trow * 64 + col_e + 7] = ((valid_2 == 1) ? row_buf_0[7] : 0.0f);
        int r_idx_3 = ch_1 * 64 + 32 + trow;
        int valid_3 = ((r_idx_3 < n_s_0) ? 1 : 0);
        long long lin_3 = ((valid_3 == 1) ? (long long)r_idx_3 * tot_rows_0 / (long long)n_s_0 : 0ll);
        int gh_3 = h_kv + (int)(lin_3 % 1ll);
        int tok_3 = (int)(lin_3 / 1ll);
        alignas(8) float vload_3[8];
        if (valid_3 == 1) {
            {
                const uint4* _vptr_85 = reinterpret_cast<const uint4*>(K + (k_batch_base + gh_3 * k_stride_h + tok_3 * k_stride_s) + 0);
                uint4 _vld_85[1];
                #pragma unroll
                for (int _blk = 0; _blk < 1; _blk++) {
                    _vld_85[_blk] = _vptr_85[_blk];
                    uint32_t* _vpairs_85 = reinterpret_cast<uint32_t*>(&_vld_85[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_3[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_85[_pair]) << 16);
                        (&vload_3[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_85[_pair]) & 0xffff0000u);
                    }
                }
            }
            float _sub_86;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_86) : "f"(vload_3[0]), "f"(mk[0]));
            row_buf_0[0] = _sub_86;
            float _sub_87;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_87) : "f"(vload_3[1]), "f"(mk[1]));
            row_buf_0[1] = _sub_87;
            float _sub_88;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_88) : "f"(vload_3[2]), "f"(mk[2]));
            row_buf_0[2] = _sub_88;
            float _sub_89;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_89) : "f"(vload_3[3]), "f"(mk[3]));
            row_buf_0[3] = _sub_89;
            float _sub_90;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_90) : "f"(vload_3[4]), "f"(mk[4]));
            row_buf_0[4] = _sub_90;
            float _sub_91;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_91) : "f"(vload_3[5]), "f"(mk[5]));
            row_buf_0[5] = _sub_91;
            float _sub_92;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_92) : "f"(vload_3[6]), "f"(mk[6]));
            row_buf_0[6] = _sub_92;
            float _sub_93;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_93) : "f"(vload_3[7]), "f"(mk[7]));
            row_buf_0[7] = _sub_93;
        } else {
            row_buf_0[0] = 0.0f;
            row_buf_0[1] = 0.0f;
            row_buf_0[2] = 0.0f;
            row_buf_0[3] = 0.0f;
            row_buf_0[4] = 0.0f;
            row_buf_0[5] = 0.0f;
            row_buf_0[6] = 0.0f;
            row_buf_0[7] = 0.0f;
        }
        row_buf_0[0] = row_buf_0[0] * (sgn_hi * 0.125f);
        row_buf_0[1] = row_buf_0[1] * (sgn_hi * -0.125f);
        row_buf_0[2] = row_buf_0[2] * (sgn_hi * 0.125f);
        row_buf_0[3] = row_buf_0[3] * (sgn_hi * 0.125f);
        row_buf_0[4] = row_buf_0[4] * (sgn_hi * -0.125f);
        row_buf_0[5] = row_buf_0[5] * (sgn_hi * 0.125f);
        row_buf_0[6] = row_buf_0[6] * (sgn_hi * -0.125f);
        row_buf_0[7] = row_buf_0[7] * (sgn_hi * -0.125f);
        tmp_0[0] = row_buf_0[0] + row_buf_0[1];
        tmp_0[1] = row_buf_0[0] - row_buf_0[1];
        tmp_0[2] = row_buf_0[2] + row_buf_0[3];
        tmp_0[3] = row_buf_0[2] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[5];
        tmp_0[5] = row_buf_0[4] - row_buf_0[5];
        tmp_0[6] = row_buf_0[6] + row_buf_0[7];
        tmp_0[7] = row_buf_0[6] - row_buf_0[7];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        tmp_0[0] = row_buf_0[0] + row_buf_0[2];
        tmp_0[1] = row_buf_0[1] + row_buf_0[3];
        tmp_0[2] = row_buf_0[0] - row_buf_0[2];
        tmp_0[3] = row_buf_0[1] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[6];
        tmp_0[5] = row_buf_0[5] + row_buf_0[7];
        tmp_0[6] = row_buf_0[4] - row_buf_0[6];
        tmp_0[7] = row_buf_0[5] - row_buf_0[7];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        tmp_0[0] = row_buf_0[0] + row_buf_0[4];
        tmp_0[1] = row_buf_0[1] + row_buf_0[5];
        tmp_0[2] = row_buf_0[2] + row_buf_0[6];
        tmp_0[3] = row_buf_0[3] + row_buf_0[7];
        tmp_0[4] = row_buf_0[0] - row_buf_0[4];
        tmp_0[5] = row_buf_0[1] - row_buf_0[5];
        tmp_0[6] = row_buf_0[2] - row_buf_0[6];
        tmp_0[7] = row_buf_0[3] - row_buf_0[7];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        float _shfl_xor_sync_94 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 1);
        tmp_0[0] = _shfl_xor_sync_94;
        float _shfl_xor_sync_95 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 1);
        tmp_0[1] = _shfl_xor_sync_95;
        float _shfl_xor_sync_96 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 1);
        tmp_0[2] = _shfl_xor_sync_96;
        float _shfl_xor_sync_97 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 1);
        tmp_0[3] = _shfl_xor_sync_97;
        float _shfl_xor_sync_98 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 1);
        tmp_0[4] = _shfl_xor_sync_98;
        float _shfl_xor_sync_99 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 1);
        tmp_0[5] = _shfl_xor_sync_99;
        float _shfl_xor_sync_100 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 1);
        tmp_0[6] = _shfl_xor_sync_100;
        float _shfl_xor_sync_101 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 1);
        tmp_0[7] = _shfl_xor_sync_101;
        row_buf_0[0] = (((sub & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        float _shfl_xor_sync_102 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 2);
        tmp_0[0] = _shfl_xor_sync_102;
        float _shfl_xor_sync_103 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 2);
        tmp_0[1] = _shfl_xor_sync_103;
        float _shfl_xor_sync_104 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 2);
        tmp_0[2] = _shfl_xor_sync_104;
        float _shfl_xor_sync_105 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 2);
        tmp_0[3] = _shfl_xor_sync_105;
        float _shfl_xor_sync_106 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 2);
        tmp_0[4] = _shfl_xor_sync_106;
        float _shfl_xor_sync_107 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 2);
        tmp_0[5] = _shfl_xor_sync_107;
        float _shfl_xor_sync_108 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 2);
        tmp_0[6] = _shfl_xor_sync_108;
        float _shfl_xor_sync_109 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 2);
        tmp_0[7] = _shfl_xor_sync_109;
        row_buf_0[0] = (((sub >> 1 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 1 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 1 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 1 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 1 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 1 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 1 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 1 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        float _shfl_xor_sync_110 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 4);
        tmp_0[0] = _shfl_xor_sync_110;
        float _shfl_xor_sync_111 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 4);
        tmp_0[1] = _shfl_xor_sync_111;
        float _shfl_xor_sync_112 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 4);
        tmp_0[2] = _shfl_xor_sync_112;
        float _shfl_xor_sync_113 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 4);
        tmp_0[3] = _shfl_xor_sync_113;
        float _shfl_xor_sync_114 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 4);
        tmp_0[4] = _shfl_xor_sync_114;
        float _shfl_xor_sync_115 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 4);
        tmp_0[5] = _shfl_xor_sync_115;
        float _shfl_xor_sync_116 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 4);
        tmp_0[6] = _shfl_xor_sync_116;
        float _shfl_xor_sync_117 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 4);
        tmp_0[7] = _shfl_xor_sync_117;
        row_buf_0[0] = (((sub >> 2 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 2 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 2 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 2 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 2 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 2 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 2 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 2 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        x_smem[(32 + trow) * 64 + col_e] = ((valid_3 == 1) ? row_buf_0[0] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 1] = ((valid_3 == 1) ? row_buf_0[1] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 2] = ((valid_3 == 1) ? row_buf_0[2] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 3] = ((valid_3 == 1) ? row_buf_0[3] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 4] = ((valid_3 == 1) ? row_buf_0[4] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 5] = ((valid_3 == 1) ? row_buf_0[5] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 6] = ((valid_3 == 1) ? row_buf_0[6] : 0.0f);
        x_smem[(32 + trow) * 64 + col_e + 7] = ((valid_3 == 1) ? row_buf_0[7] : 0.0f);
        __syncthreads();
        #pragma unroll 4
        for (int t_1 = 0; t_1 < 64; t_1++) {
            int row_off_1 = t_1 * 64;
            a_reg_0[0] = x_smem[row_off_1 + tr];
            b_reg_0[0] = x_smem[row_off_1 + tc];
            a_reg_0[1] = x_smem[row_off_1 + tr + 16];
            b_reg_0[1] = x_smem[row_off_1 + tc + 16];
            a_reg_0[2] = x_smem[row_off_1 + tr + 32];
            b_reg_0[2] = x_smem[row_off_1 + tc + 32];
            a_reg_0[3] = x_smem[row_off_1 + tr + 48];
            b_reg_0[3] = x_smem[row_off_1 + tc + 48];
            float ai_4 = a_reg_0[0];
            g_acc_0[0] = __fmaf_rn(ai_4, b_reg_0[0], g_acc_0[0]);
            g_acc_0[1] = __fmaf_rn(ai_4, b_reg_0[1], g_acc_0[1]);
            g_acc_0[2] = __fmaf_rn(ai_4, b_reg_0[2], g_acc_0[2]);
            g_acc_0[3] = __fmaf_rn(ai_4, b_reg_0[3], g_acc_0[3]);
            float ai_5 = a_reg_0[1];
            g_acc_0[4] = __fmaf_rn(ai_5, b_reg_0[0], g_acc_0[4]);
            g_acc_0[5] = __fmaf_rn(ai_5, b_reg_0[1], g_acc_0[5]);
            g_acc_0[6] = __fmaf_rn(ai_5, b_reg_0[2], g_acc_0[6]);
            g_acc_0[7] = __fmaf_rn(ai_5, b_reg_0[3], g_acc_0[7]);
            float ai_6 = a_reg_0[2];
            g_acc_0[8] = __fmaf_rn(ai_6, b_reg_0[0], g_acc_0[8]);
            g_acc_0[9] = __fmaf_rn(ai_6, b_reg_0[1], g_acc_0[9]);
            g_acc_0[10] = __fmaf_rn(ai_6, b_reg_0[2], g_acc_0[10]);
            g_acc_0[11] = __fmaf_rn(ai_6, b_reg_0[3], g_acc_0[11]);
            float ai_7 = a_reg_0[3];
            g_acc_0[12] = __fmaf_rn(ai_7, b_reg_0[0], g_acc_0[12]);
            g_acc_0[13] = __fmaf_rn(ai_7, b_reg_0[1], g_acc_0[13]);
            g_acc_0[14] = __fmaf_rn(ai_7, b_reg_0[2], g_acc_0[14]);
            g_acc_0[15] = __fmaf_rn(ai_7, b_reg_0[3], g_acc_0[15]);
        }
        __syncthreads();
    }
    if (tr == tc) {
        float dsum_1 = 0.0f;
        dsum_1 = dsum_1 + g_acc_0[0];
        dsum_1 = dsum_1 + g_acc_0[5];
        dsum_1 = dsum_1 + g_acc_0[10];
        dsum_1 = dsum_1 + g_acc_0[15];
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
    g_smem[gc_16] = __fmaf_rn(g_acc_0[0], inv_tr_0, g_smem[gc_16]);
    int gc_17 = gr_4 + tc + 16;
    g_smem[gc_17] = __fmaf_rn(g_acc_0[1], inv_tr_0, g_smem[gc_17]);
    int gc_18 = gr_4 + tc + 32;
    g_smem[gc_18] = __fmaf_rn(g_acc_0[2], inv_tr_0, g_smem[gc_18]);
    int gc_19 = gr_4 + tc + 48;
    g_smem[gc_19] = __fmaf_rn(g_acc_0[3], inv_tr_0, g_smem[gc_19]);
    int gr_5 = (tr + 16) * 64;
    int gc_20 = gr_5 + tc;
    g_smem[gc_20] = __fmaf_rn(g_acc_0[4], inv_tr_0, g_smem[gc_20]);
    int gc_21 = gr_5 + tc + 16;
    g_smem[gc_21] = __fmaf_rn(g_acc_0[5], inv_tr_0, g_smem[gc_21]);
    int gc_22 = gr_5 + tc + 32;
    g_smem[gc_22] = __fmaf_rn(g_acc_0[6], inv_tr_0, g_smem[gc_22]);
    int gc_23 = gr_5 + tc + 48;
    g_smem[gc_23] = __fmaf_rn(g_acc_0[7], inv_tr_0, g_smem[gc_23]);
    int gr_6 = (tr + 32) * 64;
    int gc_24 = gr_6 + tc;
    g_smem[gc_24] = __fmaf_rn(g_acc_0[8], inv_tr_0, g_smem[gc_24]);
    int gc_25 = gr_6 + tc + 16;
    g_smem[gc_25] = __fmaf_rn(g_acc_0[9], inv_tr_0, g_smem[gc_25]);
    int gc_26 = gr_6 + tc + 32;
    g_smem[gc_26] = __fmaf_rn(g_acc_0[10], inv_tr_0, g_smem[gc_26]);
    int gc_27 = gr_6 + tc + 48;
    g_smem[gc_27] = __fmaf_rn(g_acc_0[11], inv_tr_0, g_smem[gc_27]);
    int gr_7 = (tr + 48) * 64;
    int gc_28 = gr_7 + tc;
    g_smem[gc_28] = __fmaf_rn(g_acc_0[12], inv_tr_0, g_smem[gc_28]);
    int gc_29 = gr_7 + tc + 16;
    g_smem[gc_29] = __fmaf_rn(g_acc_0[13], inv_tr_0, g_smem[gc_29]);
    int gc_30 = gr_7 + tc + 32;
    g_smem[gc_30] = __fmaf_rn(g_acc_0[14], inv_tr_0, g_smem[gc_30]);
    int gc_31 = gr_7 + tc + 48;
    g_smem[gc_31] = __fmaf_rn(g_acc_0[15], inv_tr_0, g_smem[gc_31]);
    __syncthreads();
    int lin_b_0 = tid;
    int row_h_0 = lin_b_0 / 16;
    int col_j_0 = lin_b_0 % 16;
    int mask_0 = row_h_0 & (col_j_0 * 5 + 3 & 63);
    int par_0 = mask_0 ^ mask_0 >> 4;
    par_0 = par_0 ^ par_0 >> 2;
    par_0 = par_0 ^ par_0 >> 1;
    b_smem[row_h_0 * 17 + col_j_0] = (((par_0 & 1) == 1) ? -0.125f : 0.125f);
    int lin_b_1 = tid + 256;
    int row_h_1 = lin_b_1 / 16;
    int col_j_1 = lin_b_1 % 16;
    int mask_1 = row_h_1 & (col_j_1 * 5 + 3 & 63);
    int par_1 = mask_1 ^ mask_1 >> 4;
    par_1 = par_1 ^ par_1 >> 2;
    par_1 = par_1 ^ par_1 >> 1;
    b_smem[row_h_1 * 17 + col_j_1] = (((par_1 & 1) == 1) ? -0.125f : 0.125f);
    int lin_b_2 = tid + 512;
    int row_h_2 = lin_b_2 / 16;
    int col_j_2 = lin_b_2 % 16;
    int mask_2 = row_h_2 & (col_j_2 * 5 + 3 & 63);
    int par_2 = mask_2 ^ mask_2 >> 4;
    par_2 = par_2 ^ par_2 >> 2;
    par_2 = par_2 ^ par_2 >> 1;
    b_smem[row_h_2 * 17 + col_j_2] = (((par_2 & 1) == 1) ? -0.125f : 0.125f);
    int lin_b_3 = tid + 768;
    int row_h_3 = lin_b_3 / 16;
    int col_j_3 = lin_b_3 % 16;
    int mask_3 = row_h_3 & (col_j_3 * 5 + 3 & 63);
    int par_3 = mask_3 ^ mask_3 >> 4;
    par_3 = par_3 ^ par_3 >> 2;
    par_3 = par_3 ^ par_3 >> 1;
    b_smem[row_h_3 * 17 + col_j_3] = (((par_3 & 1) == 1) ? -0.125f : 0.125f);
    __syncthreads();
    for (int it = 0; it < 2; it++) {
        alignas(8) float y_acc[4];
        y_acc[0] = 0.0f;
        y_acc[1] = 0.0f;
        y_acc[2] = 0.0f;
        y_acc[3] = 0.0f;
        #pragma unroll 4
        for (int kk = 0; kk < 64; kk++) {
            alignas(8) float av[4];
            alignas(8) float bv[1];
            av[0] = g_smem[tr * 64 + kk];
            av[1] = g_smem[(tr + 16) * 64 + kk];
            av[2] = g_smem[(tr + 32) * 64 + kk];
            av[3] = g_smem[(tr + 48) * 64 + kk];
            bv[0] = b_smem[kk * 17 + tc];
            float ai_8 = av[0];
            y_acc[0] = __fmaf_rn(ai_8, bv[0], y_acc[0]);
            float ai_9 = av[1];
            y_acc[1] = __fmaf_rn(ai_9, bv[0], y_acc[1]);
            float ai_10 = av[2];
            y_acc[2] = __fmaf_rn(ai_10, bv[0], y_acc[2]);
            float ai_11 = av[3];
            y_acc[3] = __fmaf_rn(ai_11, bv[0], y_acc[3]);
        }
        int yr_0 = tr * 17;
        y_smem[yr_0 + tc] = y_acc[0];
        int yr_1 = (tr + 16) * 17;
        y_smem[yr_1 + tc] = y_acc[1];
        int yr_2 = (tr + 32) * 17;
        y_smem[yr_2 + tc] = y_acc[2];
        int yr_3 = (tr + 48) * 17;
        y_smem[yr_3 + tc] = y_acc[3];
        __syncthreads();
        int idx_s_0 = tid;
        int si_0 = idx_s_0 / 16;
        int sj_0 = idx_s_0 % 16;
        if (si_0 >= sj_0) {
            float acc_s_0 = 0.0f;
            #pragma unroll 4
            for (int dd_0 = 0; dd_0 < 64; dd_0++) {
                acc_s_0 = __fmaf_rn(y_smem[dd_0 * 17 + si_0], y_smem[dd_0 * 17 + sj_0], acc_s_0);
            }
            s_smem[si_0 * 17 + sj_0] = acc_s_0;
        }
        __syncthreads();
        if (warp == 0) {
            alignas(8) float s_row[16];
            s_row[0] = ((lane < 16 && 0 <= lane) ? s_smem[lane * 17] : 0.0f);
            s_row[1] = ((lane < 16 && 1 <= lane) ? s_smem[lane * 17 + 1] : 0.0f);
            s_row[2] = ((lane < 16 && 2 <= lane) ? s_smem[lane * 17 + 2] : 0.0f);
            s_row[3] = ((lane < 16 && 3 <= lane) ? s_smem[lane * 17 + 3] : 0.0f);
            s_row[4] = ((lane < 16 && 4 <= lane) ? s_smem[lane * 17 + 4] : 0.0f);
            s_row[5] = ((lane < 16 && 5 <= lane) ? s_smem[lane * 17 + 5] : 0.0f);
            s_row[6] = ((lane < 16 && 6 <= lane) ? s_smem[lane * 17 + 6] : 0.0f);
            s_row[7] = ((lane < 16 && 7 <= lane) ? s_smem[lane * 17 + 7] : 0.0f);
            s_row[8] = ((lane < 16 && 8 <= lane) ? s_smem[lane * 17 + 8] : 0.0f);
            s_row[9] = ((lane < 16 && 9 <= lane) ? s_smem[lane * 17 + 9] : 0.0f);
            s_row[10] = ((lane < 16 && 10 <= lane) ? s_smem[lane * 17 + 10] : 0.0f);
            s_row[11] = ((lane < 16 && 11 <= lane) ? s_smem[lane * 17 + 11] : 0.0f);
            s_row[12] = ((lane < 16 && 12 <= lane) ? s_smem[lane * 17 + 12] : 0.0f);
            s_row[13] = ((lane < 16 && 13 <= lane) ? s_smem[lane * 17 + 13] : 0.0f);
            s_row[14] = ((lane < 16 && 14 <= lane) ? s_smem[lane * 17 + 14] : 0.0f);
            s_row[15] = ((lane < 16 && 15 <= lane) ? s_smem[lane * 17 + 15] : 0.0f);
            float s_diag_self = ((lane < 16) ? s_smem[lane * 17 + lane] : 0.0f);
            float s_diag0 = __shfl_sync(0xFFFFFFFF, s_diag_self, 0);
            float piv_0 = __shfl_sync(0xFFFFFFFF, s_row[0], 0);
            int valid_k_0 = ((piv_0 > 1e-14f && piv_0 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_118 = rsqrtf(piv_0);
            float inv_d_0 = ((valid_k_0 == 1) ? _rsqrt_118 : 0.0f);
            float l_ik_0 = ((lane >= 0 && lane < 16 && valid_k_0 == 1) ? s_row[0] * inv_d_0 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17] = l_ik_0;
            }
            if (lane == 0) {
                red_smem[0] = inv_d_0;
            }
            float l_jk_0 = __shfl_sync(0xFFFFFFFF, l_ik_0, 1);
            if (lane >= 1 && lane < 16) {
                s_row[1] = __fmaf_rn(-l_ik_0, l_jk_0, s_row[1]);
            }
            float l_jk_1 = __shfl_sync(0xFFFFFFFF, l_ik_0, 2);
            if (lane >= 2 && lane < 16) {
                s_row[2] = __fmaf_rn(-l_ik_0, l_jk_1, s_row[2]);
            }
            float l_jk_2 = __shfl_sync(0xFFFFFFFF, l_ik_0, 3);
            if (lane >= 3 && lane < 16) {
                s_row[3] = __fmaf_rn(-l_ik_0, l_jk_2, s_row[3]);
            }
            float l_jk_3 = __shfl_sync(0xFFFFFFFF, l_ik_0, 4);
            if (lane >= 4 && lane < 16) {
                s_row[4] = __fmaf_rn(-l_ik_0, l_jk_3, s_row[4]);
            }
            float l_jk_4 = __shfl_sync(0xFFFFFFFF, l_ik_0, 5);
            if (lane >= 5 && lane < 16) {
                s_row[5] = __fmaf_rn(-l_ik_0, l_jk_4, s_row[5]);
            }
            float l_jk_5 = __shfl_sync(0xFFFFFFFF, l_ik_0, 6);
            if (lane >= 6 && lane < 16) {
                s_row[6] = __fmaf_rn(-l_ik_0, l_jk_5, s_row[6]);
            }
            float l_jk_6 = __shfl_sync(0xFFFFFFFF, l_ik_0, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_0, l_jk_6, s_row[7]);
            }
            float l_jk_7 = __shfl_sync(0xFFFFFFFF, l_ik_0, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_0, l_jk_7, s_row[8]);
            }
            float l_jk_8 = __shfl_sync(0xFFFFFFFF, l_ik_0, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_0, l_jk_8, s_row[9]);
            }
            float l_jk_9 = __shfl_sync(0xFFFFFFFF, l_ik_0, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_0, l_jk_9, s_row[10]);
            }
            float l_jk_10 = __shfl_sync(0xFFFFFFFF, l_ik_0, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_0, l_jk_10, s_row[11]);
            }
            float l_jk_11 = __shfl_sync(0xFFFFFFFF, l_ik_0, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_0, l_jk_11, s_row[12]);
            }
            float l_jk_12 = __shfl_sync(0xFFFFFFFF, l_ik_0, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_0, l_jk_12, s_row[13]);
            }
            float l_jk_13 = __shfl_sync(0xFFFFFFFF, l_ik_0, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_0, l_jk_13, s_row[14]);
            }
            float l_jk_14 = __shfl_sync(0xFFFFFFFF, l_ik_0, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_0, l_jk_14, s_row[15]);
            }
            float piv_1 = __shfl_sync(0xFFFFFFFF, s_row[1], 1);
            int valid_k_1 = ((piv_1 > 1e-14f && piv_1 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_119 = rsqrtf(piv_1);
            float inv_d_1 = ((valid_k_1 == 1) ? _rsqrt_119 : 0.0f);
            float l_ik_1 = ((lane >= 1 && lane < 16 && valid_k_1 == 1) ? s_row[1] * inv_d_1 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 1] = l_ik_1;
            }
            if (lane == 1) {
                red_smem[1] = inv_d_1;
            }
            float l_jk_15 = __shfl_sync(0xFFFFFFFF, l_ik_1, 2);
            if (lane >= 2 && lane < 16) {
                s_row[2] = __fmaf_rn(-l_ik_1, l_jk_15, s_row[2]);
            }
            float l_jk_16 = __shfl_sync(0xFFFFFFFF, l_ik_1, 3);
            if (lane >= 3 && lane < 16) {
                s_row[3] = __fmaf_rn(-l_ik_1, l_jk_16, s_row[3]);
            }
            float l_jk_17 = __shfl_sync(0xFFFFFFFF, l_ik_1, 4);
            if (lane >= 4 && lane < 16) {
                s_row[4] = __fmaf_rn(-l_ik_1, l_jk_17, s_row[4]);
            }
            float l_jk_18 = __shfl_sync(0xFFFFFFFF, l_ik_1, 5);
            if (lane >= 5 && lane < 16) {
                s_row[5] = __fmaf_rn(-l_ik_1, l_jk_18, s_row[5]);
            }
            float l_jk_19 = __shfl_sync(0xFFFFFFFF, l_ik_1, 6);
            if (lane >= 6 && lane < 16) {
                s_row[6] = __fmaf_rn(-l_ik_1, l_jk_19, s_row[6]);
            }
            float l_jk_20 = __shfl_sync(0xFFFFFFFF, l_ik_1, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_1, l_jk_20, s_row[7]);
            }
            float l_jk_21 = __shfl_sync(0xFFFFFFFF, l_ik_1, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_1, l_jk_21, s_row[8]);
            }
            float l_jk_22 = __shfl_sync(0xFFFFFFFF, l_ik_1, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_1, l_jk_22, s_row[9]);
            }
            float l_jk_23 = __shfl_sync(0xFFFFFFFF, l_ik_1, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_1, l_jk_23, s_row[10]);
            }
            float l_jk_24 = __shfl_sync(0xFFFFFFFF, l_ik_1, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_1, l_jk_24, s_row[11]);
            }
            float l_jk_25 = __shfl_sync(0xFFFFFFFF, l_ik_1, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_1, l_jk_25, s_row[12]);
            }
            float l_jk_26 = __shfl_sync(0xFFFFFFFF, l_ik_1, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_1, l_jk_26, s_row[13]);
            }
            float l_jk_27 = __shfl_sync(0xFFFFFFFF, l_ik_1, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_1, l_jk_27, s_row[14]);
            }
            float l_jk_28 = __shfl_sync(0xFFFFFFFF, l_ik_1, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_1, l_jk_28, s_row[15]);
            }
            float piv_2 = __shfl_sync(0xFFFFFFFF, s_row[2], 2);
            int valid_k_2 = ((piv_2 > 1e-14f && piv_2 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_120 = rsqrtf(piv_2);
            float inv_d_2 = ((valid_k_2 == 1) ? _rsqrt_120 : 0.0f);
            float l_ik_2 = ((lane >= 2 && lane < 16 && valid_k_2 == 1) ? s_row[2] * inv_d_2 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 2] = l_ik_2;
            }
            if (lane == 2) {
                red_smem[2] = inv_d_2;
            }
            float l_jk_29 = __shfl_sync(0xFFFFFFFF, l_ik_2, 3);
            if (lane >= 3 && lane < 16) {
                s_row[3] = __fmaf_rn(-l_ik_2, l_jk_29, s_row[3]);
            }
            float l_jk_30 = __shfl_sync(0xFFFFFFFF, l_ik_2, 4);
            if (lane >= 4 && lane < 16) {
                s_row[4] = __fmaf_rn(-l_ik_2, l_jk_30, s_row[4]);
            }
            float l_jk_31 = __shfl_sync(0xFFFFFFFF, l_ik_2, 5);
            if (lane >= 5 && lane < 16) {
                s_row[5] = __fmaf_rn(-l_ik_2, l_jk_31, s_row[5]);
            }
            float l_jk_32 = __shfl_sync(0xFFFFFFFF, l_ik_2, 6);
            if (lane >= 6 && lane < 16) {
                s_row[6] = __fmaf_rn(-l_ik_2, l_jk_32, s_row[6]);
            }
            float l_jk_33 = __shfl_sync(0xFFFFFFFF, l_ik_2, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_2, l_jk_33, s_row[7]);
            }
            float l_jk_34 = __shfl_sync(0xFFFFFFFF, l_ik_2, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_2, l_jk_34, s_row[8]);
            }
            float l_jk_35 = __shfl_sync(0xFFFFFFFF, l_ik_2, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_2, l_jk_35, s_row[9]);
            }
            float l_jk_36 = __shfl_sync(0xFFFFFFFF, l_ik_2, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_2, l_jk_36, s_row[10]);
            }
            float l_jk_37 = __shfl_sync(0xFFFFFFFF, l_ik_2, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_2, l_jk_37, s_row[11]);
            }
            float l_jk_38 = __shfl_sync(0xFFFFFFFF, l_ik_2, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_2, l_jk_38, s_row[12]);
            }
            float l_jk_39 = __shfl_sync(0xFFFFFFFF, l_ik_2, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_2, l_jk_39, s_row[13]);
            }
            float l_jk_40 = __shfl_sync(0xFFFFFFFF, l_ik_2, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_2, l_jk_40, s_row[14]);
            }
            float l_jk_41 = __shfl_sync(0xFFFFFFFF, l_ik_2, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_2, l_jk_41, s_row[15]);
            }
            float piv_3 = __shfl_sync(0xFFFFFFFF, s_row[3], 3);
            int valid_k_3 = ((piv_3 > 1e-14f && piv_3 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_121 = rsqrtf(piv_3);
            float inv_d_3 = ((valid_k_3 == 1) ? _rsqrt_121 : 0.0f);
            float l_ik_3 = ((lane >= 3 && lane < 16 && valid_k_3 == 1) ? s_row[3] * inv_d_3 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 3] = l_ik_3;
            }
            if (lane == 3) {
                red_smem[3] = inv_d_3;
            }
            float l_jk_42 = __shfl_sync(0xFFFFFFFF, l_ik_3, 4);
            if (lane >= 4 && lane < 16) {
                s_row[4] = __fmaf_rn(-l_ik_3, l_jk_42, s_row[4]);
            }
            float l_jk_43 = __shfl_sync(0xFFFFFFFF, l_ik_3, 5);
            if (lane >= 5 && lane < 16) {
                s_row[5] = __fmaf_rn(-l_ik_3, l_jk_43, s_row[5]);
            }
            float l_jk_44 = __shfl_sync(0xFFFFFFFF, l_ik_3, 6);
            if (lane >= 6 && lane < 16) {
                s_row[6] = __fmaf_rn(-l_ik_3, l_jk_44, s_row[6]);
            }
            float l_jk_45 = __shfl_sync(0xFFFFFFFF, l_ik_3, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_3, l_jk_45, s_row[7]);
            }
            float l_jk_46 = __shfl_sync(0xFFFFFFFF, l_ik_3, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_3, l_jk_46, s_row[8]);
            }
            float l_jk_47 = __shfl_sync(0xFFFFFFFF, l_ik_3, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_3, l_jk_47, s_row[9]);
            }
            float l_jk_48 = __shfl_sync(0xFFFFFFFF, l_ik_3, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_3, l_jk_48, s_row[10]);
            }
            float l_jk_49 = __shfl_sync(0xFFFFFFFF, l_ik_3, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_3, l_jk_49, s_row[11]);
            }
            float l_jk_50 = __shfl_sync(0xFFFFFFFF, l_ik_3, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_3, l_jk_50, s_row[12]);
            }
            float l_jk_51 = __shfl_sync(0xFFFFFFFF, l_ik_3, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_3, l_jk_51, s_row[13]);
            }
            float l_jk_52 = __shfl_sync(0xFFFFFFFF, l_ik_3, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_3, l_jk_52, s_row[14]);
            }
            float l_jk_53 = __shfl_sync(0xFFFFFFFF, l_ik_3, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_3, l_jk_53, s_row[15]);
            }
            float piv_4 = __shfl_sync(0xFFFFFFFF, s_row[4], 4);
            int valid_k_4 = ((piv_4 > 1e-14f && piv_4 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_122 = rsqrtf(piv_4);
            float inv_d_4 = ((valid_k_4 == 1) ? _rsqrt_122 : 0.0f);
            float l_ik_4 = ((lane >= 4 && lane < 16 && valid_k_4 == 1) ? s_row[4] * inv_d_4 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 4] = l_ik_4;
            }
            if (lane == 4) {
                red_smem[4] = inv_d_4;
            }
            float l_jk_54 = __shfl_sync(0xFFFFFFFF, l_ik_4, 5);
            if (lane >= 5 && lane < 16) {
                s_row[5] = __fmaf_rn(-l_ik_4, l_jk_54, s_row[5]);
            }
            float l_jk_55 = __shfl_sync(0xFFFFFFFF, l_ik_4, 6);
            if (lane >= 6 && lane < 16) {
                s_row[6] = __fmaf_rn(-l_ik_4, l_jk_55, s_row[6]);
            }
            float l_jk_56 = __shfl_sync(0xFFFFFFFF, l_ik_4, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_4, l_jk_56, s_row[7]);
            }
            float l_jk_57 = __shfl_sync(0xFFFFFFFF, l_ik_4, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_4, l_jk_57, s_row[8]);
            }
            float l_jk_58 = __shfl_sync(0xFFFFFFFF, l_ik_4, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_4, l_jk_58, s_row[9]);
            }
            float l_jk_59 = __shfl_sync(0xFFFFFFFF, l_ik_4, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_4, l_jk_59, s_row[10]);
            }
            float l_jk_60 = __shfl_sync(0xFFFFFFFF, l_ik_4, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_4, l_jk_60, s_row[11]);
            }
            float l_jk_61 = __shfl_sync(0xFFFFFFFF, l_ik_4, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_4, l_jk_61, s_row[12]);
            }
            float l_jk_62 = __shfl_sync(0xFFFFFFFF, l_ik_4, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_4, l_jk_62, s_row[13]);
            }
            float l_jk_63 = __shfl_sync(0xFFFFFFFF, l_ik_4, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_4, l_jk_63, s_row[14]);
            }
            float l_jk_64 = __shfl_sync(0xFFFFFFFF, l_ik_4, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_4, l_jk_64, s_row[15]);
            }
            float piv_5 = __shfl_sync(0xFFFFFFFF, s_row[5], 5);
            int valid_k_5 = ((piv_5 > 1e-14f && piv_5 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_123 = rsqrtf(piv_5);
            float inv_d_5 = ((valid_k_5 == 1) ? _rsqrt_123 : 0.0f);
            float l_ik_5 = ((lane >= 5 && lane < 16 && valid_k_5 == 1) ? s_row[5] * inv_d_5 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 5] = l_ik_5;
            }
            if (lane == 5) {
                red_smem[5] = inv_d_5;
            }
            float l_jk_65 = __shfl_sync(0xFFFFFFFF, l_ik_5, 6);
            if (lane >= 6 && lane < 16) {
                s_row[6] = __fmaf_rn(-l_ik_5, l_jk_65, s_row[6]);
            }
            float l_jk_66 = __shfl_sync(0xFFFFFFFF, l_ik_5, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_5, l_jk_66, s_row[7]);
            }
            float l_jk_67 = __shfl_sync(0xFFFFFFFF, l_ik_5, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_5, l_jk_67, s_row[8]);
            }
            float l_jk_68 = __shfl_sync(0xFFFFFFFF, l_ik_5, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_5, l_jk_68, s_row[9]);
            }
            float l_jk_69 = __shfl_sync(0xFFFFFFFF, l_ik_5, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_5, l_jk_69, s_row[10]);
            }
            float l_jk_70 = __shfl_sync(0xFFFFFFFF, l_ik_5, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_5, l_jk_70, s_row[11]);
            }
            float l_jk_71 = __shfl_sync(0xFFFFFFFF, l_ik_5, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_5, l_jk_71, s_row[12]);
            }
            float l_jk_72 = __shfl_sync(0xFFFFFFFF, l_ik_5, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_5, l_jk_72, s_row[13]);
            }
            float l_jk_73 = __shfl_sync(0xFFFFFFFF, l_ik_5, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_5, l_jk_73, s_row[14]);
            }
            float l_jk_74 = __shfl_sync(0xFFFFFFFF, l_ik_5, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_5, l_jk_74, s_row[15]);
            }
            float piv_6 = __shfl_sync(0xFFFFFFFF, s_row[6], 6);
            int valid_k_6 = ((piv_6 > 1e-14f && piv_6 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_124 = rsqrtf(piv_6);
            float inv_d_6 = ((valid_k_6 == 1) ? _rsqrt_124 : 0.0f);
            float l_ik_6 = ((lane >= 6 && lane < 16 && valid_k_6 == 1) ? s_row[6] * inv_d_6 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 6] = l_ik_6;
            }
            if (lane == 6) {
                red_smem[6] = inv_d_6;
            }
            float l_jk_75 = __shfl_sync(0xFFFFFFFF, l_ik_6, 7);
            if (lane >= 7 && lane < 16) {
                s_row[7] = __fmaf_rn(-l_ik_6, l_jk_75, s_row[7]);
            }
            float l_jk_76 = __shfl_sync(0xFFFFFFFF, l_ik_6, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_6, l_jk_76, s_row[8]);
            }
            float l_jk_77 = __shfl_sync(0xFFFFFFFF, l_ik_6, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_6, l_jk_77, s_row[9]);
            }
            float l_jk_78 = __shfl_sync(0xFFFFFFFF, l_ik_6, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_6, l_jk_78, s_row[10]);
            }
            float l_jk_79 = __shfl_sync(0xFFFFFFFF, l_ik_6, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_6, l_jk_79, s_row[11]);
            }
            float l_jk_80 = __shfl_sync(0xFFFFFFFF, l_ik_6, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_6, l_jk_80, s_row[12]);
            }
            float l_jk_81 = __shfl_sync(0xFFFFFFFF, l_ik_6, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_6, l_jk_81, s_row[13]);
            }
            float l_jk_82 = __shfl_sync(0xFFFFFFFF, l_ik_6, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_6, l_jk_82, s_row[14]);
            }
            float l_jk_83 = __shfl_sync(0xFFFFFFFF, l_ik_6, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_6, l_jk_83, s_row[15]);
            }
            float piv_7 = __shfl_sync(0xFFFFFFFF, s_row[7], 7);
            int valid_k_7 = ((piv_7 > 1e-14f && piv_7 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_125 = rsqrtf(piv_7);
            float inv_d_7 = ((valid_k_7 == 1) ? _rsqrt_125 : 0.0f);
            float l_ik_7 = ((lane >= 7 && lane < 16 && valid_k_7 == 1) ? s_row[7] * inv_d_7 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 7] = l_ik_7;
            }
            if (lane == 7) {
                red_smem[7] = inv_d_7;
            }
            float l_jk_84 = __shfl_sync(0xFFFFFFFF, l_ik_7, 8);
            if (lane >= 8 && lane < 16) {
                s_row[8] = __fmaf_rn(-l_ik_7, l_jk_84, s_row[8]);
            }
            float l_jk_85 = __shfl_sync(0xFFFFFFFF, l_ik_7, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_7, l_jk_85, s_row[9]);
            }
            float l_jk_86 = __shfl_sync(0xFFFFFFFF, l_ik_7, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_7, l_jk_86, s_row[10]);
            }
            float l_jk_87 = __shfl_sync(0xFFFFFFFF, l_ik_7, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_7, l_jk_87, s_row[11]);
            }
            float l_jk_88 = __shfl_sync(0xFFFFFFFF, l_ik_7, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_7, l_jk_88, s_row[12]);
            }
            float l_jk_89 = __shfl_sync(0xFFFFFFFF, l_ik_7, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_7, l_jk_89, s_row[13]);
            }
            float l_jk_90 = __shfl_sync(0xFFFFFFFF, l_ik_7, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_7, l_jk_90, s_row[14]);
            }
            float l_jk_91 = __shfl_sync(0xFFFFFFFF, l_ik_7, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_7, l_jk_91, s_row[15]);
            }
            float piv_8 = __shfl_sync(0xFFFFFFFF, s_row[8], 8);
            int valid_k_8 = ((piv_8 > 1e-14f && piv_8 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_126 = rsqrtf(piv_8);
            float inv_d_8 = ((valid_k_8 == 1) ? _rsqrt_126 : 0.0f);
            float l_ik_8 = ((lane >= 8 && lane < 16 && valid_k_8 == 1) ? s_row[8] * inv_d_8 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 8] = l_ik_8;
            }
            if (lane == 8) {
                red_smem[8] = inv_d_8;
            }
            float l_jk_92 = __shfl_sync(0xFFFFFFFF, l_ik_8, 9);
            if (lane >= 9 && lane < 16) {
                s_row[9] = __fmaf_rn(-l_ik_8, l_jk_92, s_row[9]);
            }
            float l_jk_93 = __shfl_sync(0xFFFFFFFF, l_ik_8, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_8, l_jk_93, s_row[10]);
            }
            float l_jk_94 = __shfl_sync(0xFFFFFFFF, l_ik_8, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_8, l_jk_94, s_row[11]);
            }
            float l_jk_95 = __shfl_sync(0xFFFFFFFF, l_ik_8, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_8, l_jk_95, s_row[12]);
            }
            float l_jk_96 = __shfl_sync(0xFFFFFFFF, l_ik_8, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_8, l_jk_96, s_row[13]);
            }
            float l_jk_97 = __shfl_sync(0xFFFFFFFF, l_ik_8, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_8, l_jk_97, s_row[14]);
            }
            float l_jk_98 = __shfl_sync(0xFFFFFFFF, l_ik_8, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_8, l_jk_98, s_row[15]);
            }
            float piv_9 = __shfl_sync(0xFFFFFFFF, s_row[9], 9);
            int valid_k_9 = ((piv_9 > 1e-14f && piv_9 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_127 = rsqrtf(piv_9);
            float inv_d_9 = ((valid_k_9 == 1) ? _rsqrt_127 : 0.0f);
            float l_ik_9 = ((lane >= 9 && lane < 16 && valid_k_9 == 1) ? s_row[9] * inv_d_9 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 9] = l_ik_9;
            }
            if (lane == 9) {
                red_smem[9] = inv_d_9;
            }
            float l_jk_99 = __shfl_sync(0xFFFFFFFF, l_ik_9, 10);
            if (lane >= 10 && lane < 16) {
                s_row[10] = __fmaf_rn(-l_ik_9, l_jk_99, s_row[10]);
            }
            float l_jk_100 = __shfl_sync(0xFFFFFFFF, l_ik_9, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_9, l_jk_100, s_row[11]);
            }
            float l_jk_101 = __shfl_sync(0xFFFFFFFF, l_ik_9, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_9, l_jk_101, s_row[12]);
            }
            float l_jk_102 = __shfl_sync(0xFFFFFFFF, l_ik_9, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_9, l_jk_102, s_row[13]);
            }
            float l_jk_103 = __shfl_sync(0xFFFFFFFF, l_ik_9, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_9, l_jk_103, s_row[14]);
            }
            float l_jk_104 = __shfl_sync(0xFFFFFFFF, l_ik_9, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_9, l_jk_104, s_row[15]);
            }
            float piv_10 = __shfl_sync(0xFFFFFFFF, s_row[10], 10);
            int valid_k_10 = ((piv_10 > 1e-14f && piv_10 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_128 = rsqrtf(piv_10);
            float inv_d_10 = ((valid_k_10 == 1) ? _rsqrt_128 : 0.0f);
            float l_ik_10 = ((lane >= 10 && lane < 16 && valid_k_10 == 1) ? s_row[10] * inv_d_10 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 10] = l_ik_10;
            }
            if (lane == 10) {
                red_smem[10] = inv_d_10;
            }
            float l_jk_105 = __shfl_sync(0xFFFFFFFF, l_ik_10, 11);
            if (lane >= 11 && lane < 16) {
                s_row[11] = __fmaf_rn(-l_ik_10, l_jk_105, s_row[11]);
            }
            float l_jk_106 = __shfl_sync(0xFFFFFFFF, l_ik_10, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_10, l_jk_106, s_row[12]);
            }
            float l_jk_107 = __shfl_sync(0xFFFFFFFF, l_ik_10, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_10, l_jk_107, s_row[13]);
            }
            float l_jk_108 = __shfl_sync(0xFFFFFFFF, l_ik_10, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_10, l_jk_108, s_row[14]);
            }
            float l_jk_109 = __shfl_sync(0xFFFFFFFF, l_ik_10, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_10, l_jk_109, s_row[15]);
            }
            float piv_11 = __shfl_sync(0xFFFFFFFF, s_row[11], 11);
            int valid_k_11 = ((piv_11 > 1e-14f && piv_11 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_129 = rsqrtf(piv_11);
            float inv_d_11 = ((valid_k_11 == 1) ? _rsqrt_129 : 0.0f);
            float l_ik_11 = ((lane >= 11 && lane < 16 && valid_k_11 == 1) ? s_row[11] * inv_d_11 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 11] = l_ik_11;
            }
            if (lane == 11) {
                red_smem[11] = inv_d_11;
            }
            float l_jk_110 = __shfl_sync(0xFFFFFFFF, l_ik_11, 12);
            if (lane >= 12 && lane < 16) {
                s_row[12] = __fmaf_rn(-l_ik_11, l_jk_110, s_row[12]);
            }
            float l_jk_111 = __shfl_sync(0xFFFFFFFF, l_ik_11, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_11, l_jk_111, s_row[13]);
            }
            float l_jk_112 = __shfl_sync(0xFFFFFFFF, l_ik_11, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_11, l_jk_112, s_row[14]);
            }
            float l_jk_113 = __shfl_sync(0xFFFFFFFF, l_ik_11, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_11, l_jk_113, s_row[15]);
            }
            float piv_12 = __shfl_sync(0xFFFFFFFF, s_row[12], 12);
            int valid_k_12 = ((piv_12 > 1e-14f && piv_12 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_130 = rsqrtf(piv_12);
            float inv_d_12 = ((valid_k_12 == 1) ? _rsqrt_130 : 0.0f);
            float l_ik_12 = ((lane >= 12 && lane < 16 && valid_k_12 == 1) ? s_row[12] * inv_d_12 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 12] = l_ik_12;
            }
            if (lane == 12) {
                red_smem[12] = inv_d_12;
            }
            float l_jk_114 = __shfl_sync(0xFFFFFFFF, l_ik_12, 13);
            if (lane >= 13 && lane < 16) {
                s_row[13] = __fmaf_rn(-l_ik_12, l_jk_114, s_row[13]);
            }
            float l_jk_115 = __shfl_sync(0xFFFFFFFF, l_ik_12, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_12, l_jk_115, s_row[14]);
            }
            float l_jk_116 = __shfl_sync(0xFFFFFFFF, l_ik_12, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_12, l_jk_116, s_row[15]);
            }
            float piv_13 = __shfl_sync(0xFFFFFFFF, s_row[13], 13);
            int valid_k_13 = ((piv_13 > 1e-14f && piv_13 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_131 = rsqrtf(piv_13);
            float inv_d_13 = ((valid_k_13 == 1) ? _rsqrt_131 : 0.0f);
            float l_ik_13 = ((lane >= 13 && lane < 16 && valid_k_13 == 1) ? s_row[13] * inv_d_13 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 13] = l_ik_13;
            }
            if (lane == 13) {
                red_smem[13] = inv_d_13;
            }
            float l_jk_117 = __shfl_sync(0xFFFFFFFF, l_ik_13, 14);
            if (lane >= 14 && lane < 16) {
                s_row[14] = __fmaf_rn(-l_ik_13, l_jk_117, s_row[14]);
            }
            float l_jk_118 = __shfl_sync(0xFFFFFFFF, l_ik_13, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_13, l_jk_118, s_row[15]);
            }
            float piv_14 = __shfl_sync(0xFFFFFFFF, s_row[14], 14);
            int valid_k_14 = ((piv_14 > 1e-14f && piv_14 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_132 = rsqrtf(piv_14);
            float inv_d_14 = ((valid_k_14 == 1) ? _rsqrt_132 : 0.0f);
            float l_ik_14 = ((lane >= 14 && lane < 16 && valid_k_14 == 1) ? s_row[14] * inv_d_14 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 14] = l_ik_14;
            }
            if (lane == 14) {
                red_smem[14] = inv_d_14;
            }
            float l_jk_119 = __shfl_sync(0xFFFFFFFF, l_ik_14, 15);
            if (lane >= 15 && lane < 16) {
                s_row[15] = __fmaf_rn(-l_ik_14, l_jk_119, s_row[15]);
            }
            float piv_15 = __shfl_sync(0xFFFFFFFF, s_row[15], 15);
            int valid_k_15 = ((piv_15 > 1e-14f && piv_15 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_133 = rsqrtf(piv_15);
            float inv_d_15 = ((valid_k_15 == 1) ? _rsqrt_133 : 0.0f);
            float l_ik_15 = ((lane >= 15 && lane < 16 && valid_k_15 == 1) ? s_row[15] * inv_d_15 : 0.0f);
            if (lane < 16) {
                s_smem[lane * 17 + 15] = l_ik_15;
            }
            if (lane == 15) {
                red_smem[15] = inv_d_15;
            }
        }
        __syncthreads();
        if (tid < 64) {
            alignas(8) float b_row[16];
            int y_row_off = tid * 17;
            float val_0 = y_smem[y_row_off];
            int l_off_0 = 0;
            float bj_0 = val_0 * red_smem[0];
            b_row[0] = bj_0;
            b_smem[y_row_off] = bj_0;
            float val_1 = y_smem[y_row_off + 1];
            int l_off_1 = 17;
            val_1 = __fmaf_rn(-s_smem[l_off_1], b_row[0], val_1);
            float bj_1 = val_1 * red_smem[1];
            b_row[1] = bj_1;
            b_smem[y_row_off + 1] = bj_1;
            float val_2 = y_smem[y_row_off + 2];
            int l_off_2 = 34;
            val_2 = __fmaf_rn(-s_smem[l_off_2], b_row[0], val_2);
            val_2 = __fmaf_rn(-s_smem[l_off_2 + 1], b_row[1], val_2);
            float bj_2 = val_2 * red_smem[2];
            b_row[2] = bj_2;
            b_smem[y_row_off + 2] = bj_2;
            float val_3 = y_smem[y_row_off + 3];
            int l_off_3 = 51;
            val_3 = __fmaf_rn(-s_smem[l_off_3], b_row[0], val_3);
            val_3 = __fmaf_rn(-s_smem[l_off_3 + 1], b_row[1], val_3);
            val_3 = __fmaf_rn(-s_smem[l_off_3 + 2], b_row[2], val_3);
            float bj_3 = val_3 * red_smem[3];
            b_row[3] = bj_3;
            b_smem[y_row_off + 3] = bj_3;
            float val_4 = y_smem[y_row_off + 4];
            int l_off_4 = 68;
            val_4 = __fmaf_rn(-s_smem[l_off_4], b_row[0], val_4);
            val_4 = __fmaf_rn(-s_smem[l_off_4 + 1], b_row[1], val_4);
            val_4 = __fmaf_rn(-s_smem[l_off_4 + 2], b_row[2], val_4);
            val_4 = __fmaf_rn(-s_smem[l_off_4 + 3], b_row[3], val_4);
            float bj_4 = val_4 * red_smem[4];
            b_row[4] = bj_4;
            b_smem[y_row_off + 4] = bj_4;
            float val_5 = y_smem[y_row_off + 5];
            int l_off_5 = 85;
            val_5 = __fmaf_rn(-s_smem[l_off_5], b_row[0], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 1], b_row[1], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 2], b_row[2], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 3], b_row[3], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 4], b_row[4], val_5);
            float bj_5 = val_5 * red_smem[5];
            b_row[5] = bj_5;
            b_smem[y_row_off + 5] = bj_5;
            float val_6 = y_smem[y_row_off + 6];
            int l_off_6 = 102;
            val_6 = __fmaf_rn(-s_smem[l_off_6], b_row[0], val_6);
            val_6 = __fmaf_rn(-s_smem[l_off_6 + 1], b_row[1], val_6);
            val_6 = __fmaf_rn(-s_smem[l_off_6 + 2], b_row[2], val_6);
            val_6 = __fmaf_rn(-s_smem[l_off_6 + 3], b_row[3], val_6);
            val_6 = __fmaf_rn(-s_smem[l_off_6 + 4], b_row[4], val_6);
            val_6 = __fmaf_rn(-s_smem[l_off_6 + 5], b_row[5], val_6);
            float bj_6 = val_6 * red_smem[6];
            b_row[6] = bj_6;
            b_smem[y_row_off + 6] = bj_6;
            float val_7 = y_smem[y_row_off + 7];
            int l_off_7 = 119;
            val_7 = __fmaf_rn(-s_smem[l_off_7], b_row[0], val_7);
            val_7 = __fmaf_rn(-s_smem[l_off_7 + 1], b_row[1], val_7);
            val_7 = __fmaf_rn(-s_smem[l_off_7 + 2], b_row[2], val_7);
            val_7 = __fmaf_rn(-s_smem[l_off_7 + 3], b_row[3], val_7);
            val_7 = __fmaf_rn(-s_smem[l_off_7 + 4], b_row[4], val_7);
            val_7 = __fmaf_rn(-s_smem[l_off_7 + 5], b_row[5], val_7);
            val_7 = __fmaf_rn(-s_smem[l_off_7 + 6], b_row[6], val_7);
            float bj_7 = val_7 * red_smem[7];
            b_row[7] = bj_7;
            b_smem[y_row_off + 7] = bj_7;
            float val_8 = y_smem[y_row_off + 8];
            int l_off_8 = 136;
            val_8 = __fmaf_rn(-s_smem[l_off_8], b_row[0], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 1], b_row[1], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 2], b_row[2], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 3], b_row[3], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 4], b_row[4], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 5], b_row[5], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 6], b_row[6], val_8);
            val_8 = __fmaf_rn(-s_smem[l_off_8 + 7], b_row[7], val_8);
            float bj_8 = val_8 * red_smem[8];
            b_row[8] = bj_8;
            b_smem[y_row_off + 8] = bj_8;
            float val_9 = y_smem[y_row_off + 9];
            int l_off_9 = 153;
            val_9 = __fmaf_rn(-s_smem[l_off_9], b_row[0], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 1], b_row[1], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 2], b_row[2], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 3], b_row[3], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 4], b_row[4], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 5], b_row[5], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 6], b_row[6], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 7], b_row[7], val_9);
            val_9 = __fmaf_rn(-s_smem[l_off_9 + 8], b_row[8], val_9);
            float bj_9 = val_9 * red_smem[9];
            b_row[9] = bj_9;
            b_smem[y_row_off + 9] = bj_9;
            float val_10 = y_smem[y_row_off + 10];
            int l_off_10 = 170;
            val_10 = __fmaf_rn(-s_smem[l_off_10], b_row[0], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 1], b_row[1], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 2], b_row[2], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 3], b_row[3], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 4], b_row[4], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 5], b_row[5], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 6], b_row[6], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 7], b_row[7], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 8], b_row[8], val_10);
            val_10 = __fmaf_rn(-s_smem[l_off_10 + 9], b_row[9], val_10);
            float bj_10 = val_10 * red_smem[10];
            b_row[10] = bj_10;
            b_smem[y_row_off + 10] = bj_10;
            float val_11 = y_smem[y_row_off + 11];
            int l_off_11 = 187;
            val_11 = __fmaf_rn(-s_smem[l_off_11], b_row[0], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 1], b_row[1], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 2], b_row[2], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 3], b_row[3], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 4], b_row[4], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 5], b_row[5], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 6], b_row[6], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 7], b_row[7], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 8], b_row[8], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 9], b_row[9], val_11);
            val_11 = __fmaf_rn(-s_smem[l_off_11 + 10], b_row[10], val_11);
            float bj_11 = val_11 * red_smem[11];
            b_row[11] = bj_11;
            b_smem[y_row_off + 11] = bj_11;
            float val_12 = y_smem[y_row_off + 12];
            int l_off_12 = 204;
            val_12 = __fmaf_rn(-s_smem[l_off_12], b_row[0], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 1], b_row[1], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 2], b_row[2], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 3], b_row[3], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 4], b_row[4], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 5], b_row[5], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 6], b_row[6], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 7], b_row[7], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 8], b_row[8], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 9], b_row[9], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 10], b_row[10], val_12);
            val_12 = __fmaf_rn(-s_smem[l_off_12 + 11], b_row[11], val_12);
            float bj_12 = val_12 * red_smem[12];
            b_row[12] = bj_12;
            b_smem[y_row_off + 12] = bj_12;
            float val_13 = y_smem[y_row_off + 13];
            int l_off_13 = 221;
            val_13 = __fmaf_rn(-s_smem[l_off_13], b_row[0], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 1], b_row[1], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 2], b_row[2], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 3], b_row[3], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 4], b_row[4], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 5], b_row[5], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 6], b_row[6], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 7], b_row[7], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 8], b_row[8], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 9], b_row[9], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 10], b_row[10], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 11], b_row[11], val_13);
            val_13 = __fmaf_rn(-s_smem[l_off_13 + 12], b_row[12], val_13);
            float bj_13 = val_13 * red_smem[13];
            b_row[13] = bj_13;
            b_smem[y_row_off + 13] = bj_13;
            float val_14 = y_smem[y_row_off + 14];
            int l_off_14 = 238;
            val_14 = __fmaf_rn(-s_smem[l_off_14], b_row[0], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 1], b_row[1], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 2], b_row[2], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 3], b_row[3], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 4], b_row[4], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 5], b_row[5], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 6], b_row[6], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 7], b_row[7], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 8], b_row[8], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 9], b_row[9], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 10], b_row[10], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 11], b_row[11], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 12], b_row[12], val_14);
            val_14 = __fmaf_rn(-s_smem[l_off_14 + 13], b_row[13], val_14);
            float bj_14 = val_14 * red_smem[14];
            b_row[14] = bj_14;
            b_smem[y_row_off + 14] = bj_14;
            float val_15 = y_smem[y_row_off + 15];
            int l_off_15 = 255;
            val_15 = __fmaf_rn(-s_smem[l_off_15], b_row[0], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 1], b_row[1], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 2], b_row[2], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 3], b_row[3], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 4], b_row[4], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 5], b_row[5], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 6], b_row[6], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 7], b_row[7], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 8], b_row[8], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 9], b_row[9], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 10], b_row[10], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 11], b_row[11], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 12], b_row[12], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 13], b_row[13], val_15);
            val_15 = __fmaf_rn(-s_smem[l_off_15 + 14], b_row[14], val_15);
            float bj_15 = val_15 * red_smem[15];
            b_row[15] = bj_15;
            b_smem[y_row_off + 15] = bj_15;
        }
        __syncthreads();
    }
    int lin_b_4 = tid;
    int row_h_4 = lin_b_4 / 16;
    int col_j_4 = lin_b_4 % 16;
    y_smem[row_h_4 * 17 + col_j_4] = b_smem[row_h_4 * 17 + col_j_4];
    int lin_b_5 = tid + 256;
    int row_h_5 = lin_b_5 / 16;
    int col_j_5 = lin_b_5 % 16;
    y_smem[row_h_5 * 17 + col_j_5] = b_smem[row_h_5 * 17 + col_j_5];
    int lin_b_6 = tid + 512;
    int row_h_6 = lin_b_6 / 16;
    int col_j_6 = lin_b_6 % 16;
    y_smem[row_h_6 * 17 + col_j_6] = b_smem[row_h_6 * 17 + col_j_6];
    int lin_b_7 = tid + 768;
    int row_h_7 = lin_b_7 / 16;
    int col_j_7 = lin_b_7 % 16;
    y_smem[row_h_7 * 17 + col_j_7] = b_smem[row_h_7 * 17 + col_j_7];
    __syncthreads();
    int idx_s_1 = tid;
    int si_1 = idx_s_1 / 16;
    int sj_1 = idx_s_1 % 16;
    if (si_1 >= sj_1) {
        float acc_s_1 = 0.0f;
        #pragma unroll 4
        for (int dd_1 = 0; dd_1 < 64; dd_1++) {
            acc_s_1 = __fmaf_rn(y_smem[dd_1 * 17 + si_1], y_smem[dd_1 * 17 + sj_1], acc_s_1);
        }
        s_smem[si_1 * 17 + sj_1] = acc_s_1;
    }
    __syncthreads();
    if (warp == 0) {
        alignas(8) float s_row_1[16];
        s_row_1[0] = ((lane < 16 && 0 <= lane) ? s_smem[lane * 17] : 0.0f);
        s_row_1[1] = ((lane < 16 && 1 <= lane) ? s_smem[lane * 17 + 1] : 0.0f);
        s_row_1[2] = ((lane < 16 && 2 <= lane) ? s_smem[lane * 17 + 2] : 0.0f);
        s_row_1[3] = ((lane < 16 && 3 <= lane) ? s_smem[lane * 17 + 3] : 0.0f);
        s_row_1[4] = ((lane < 16 && 4 <= lane) ? s_smem[lane * 17 + 4] : 0.0f);
        s_row_1[5] = ((lane < 16 && 5 <= lane) ? s_smem[lane * 17 + 5] : 0.0f);
        s_row_1[6] = ((lane < 16 && 6 <= lane) ? s_smem[lane * 17 + 6] : 0.0f);
        s_row_1[7] = ((lane < 16 && 7 <= lane) ? s_smem[lane * 17 + 7] : 0.0f);
        s_row_1[8] = ((lane < 16 && 8 <= lane) ? s_smem[lane * 17 + 8] : 0.0f);
        s_row_1[9] = ((lane < 16 && 9 <= lane) ? s_smem[lane * 17 + 9] : 0.0f);
        s_row_1[10] = ((lane < 16 && 10 <= lane) ? s_smem[lane * 17 + 10] : 0.0f);
        s_row_1[11] = ((lane < 16 && 11 <= lane) ? s_smem[lane * 17 + 11] : 0.0f);
        s_row_1[12] = ((lane < 16 && 12 <= lane) ? s_smem[lane * 17 + 12] : 0.0f);
        s_row_1[13] = ((lane < 16 && 13 <= lane) ? s_smem[lane * 17 + 13] : 0.0f);
        s_row_1[14] = ((lane < 16 && 14 <= lane) ? s_smem[lane * 17 + 14] : 0.0f);
        s_row_1[15] = ((lane < 16 && 15 <= lane) ? s_smem[lane * 17 + 15] : 0.0f);
        float s_diag_self_1 = ((lane < 16) ? s_smem[lane * 17 + lane] : 0.0f);
        float s_diag0_1 = __shfl_sync(0xFFFFFFFF, s_diag_self_1, 0);
        float piv_16 = __shfl_sync(0xFFFFFFFF, s_row_1[0], 0);
        int valid_k_16 = ((piv_16 > 1e-14f && piv_16 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_134 = rsqrtf(piv_16);
        float inv_d_16 = ((valid_k_16 == 1) ? _rsqrt_134 : 0.0f);
        float l_ik_16 = ((lane >= 0 && lane < 16 && valid_k_16 == 1) ? s_row_1[0] * inv_d_16 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17] = l_ik_16;
        }
        if (lane == 0) {
            red_smem[0] = inv_d_16;
        }
        float l_jk_120 = __shfl_sync(0xFFFFFFFF, l_ik_16, 1);
        if (lane >= 1 && lane < 16) {
            s_row_1[1] = __fmaf_rn(-l_ik_16, l_jk_120, s_row_1[1]);
        }
        float l_jk_121 = __shfl_sync(0xFFFFFFFF, l_ik_16, 2);
        if (lane >= 2 && lane < 16) {
            s_row_1[2] = __fmaf_rn(-l_ik_16, l_jk_121, s_row_1[2]);
        }
        float l_jk_122 = __shfl_sync(0xFFFFFFFF, l_ik_16, 3);
        if (lane >= 3 && lane < 16) {
            s_row_1[3] = __fmaf_rn(-l_ik_16, l_jk_122, s_row_1[3]);
        }
        float l_jk_123 = __shfl_sync(0xFFFFFFFF, l_ik_16, 4);
        if (lane >= 4 && lane < 16) {
            s_row_1[4] = __fmaf_rn(-l_ik_16, l_jk_123, s_row_1[4]);
        }
        float l_jk_124 = __shfl_sync(0xFFFFFFFF, l_ik_16, 5);
        if (lane >= 5 && lane < 16) {
            s_row_1[5] = __fmaf_rn(-l_ik_16, l_jk_124, s_row_1[5]);
        }
        float l_jk_125 = __shfl_sync(0xFFFFFFFF, l_ik_16, 6);
        if (lane >= 6 && lane < 16) {
            s_row_1[6] = __fmaf_rn(-l_ik_16, l_jk_125, s_row_1[6]);
        }
        float l_jk_126 = __shfl_sync(0xFFFFFFFF, l_ik_16, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_16, l_jk_126, s_row_1[7]);
        }
        float l_jk_127 = __shfl_sync(0xFFFFFFFF, l_ik_16, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_16, l_jk_127, s_row_1[8]);
        }
        float l_jk_128 = __shfl_sync(0xFFFFFFFF, l_ik_16, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_16, l_jk_128, s_row_1[9]);
        }
        float l_jk_129 = __shfl_sync(0xFFFFFFFF, l_ik_16, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_16, l_jk_129, s_row_1[10]);
        }
        float l_jk_130 = __shfl_sync(0xFFFFFFFF, l_ik_16, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_16, l_jk_130, s_row_1[11]);
        }
        float l_jk_131 = __shfl_sync(0xFFFFFFFF, l_ik_16, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_16, l_jk_131, s_row_1[12]);
        }
        float l_jk_132 = __shfl_sync(0xFFFFFFFF, l_ik_16, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_16, l_jk_132, s_row_1[13]);
        }
        float l_jk_133 = __shfl_sync(0xFFFFFFFF, l_ik_16, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_16, l_jk_133, s_row_1[14]);
        }
        float l_jk_134 = __shfl_sync(0xFFFFFFFF, l_ik_16, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_16, l_jk_134, s_row_1[15]);
        }
        float piv_17 = __shfl_sync(0xFFFFFFFF, s_row_1[1], 1);
        int valid_k_17 = ((piv_17 > 1e-14f && piv_17 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_135 = rsqrtf(piv_17);
        float inv_d_17 = ((valid_k_17 == 1) ? _rsqrt_135 : 0.0f);
        float l_ik_17 = ((lane >= 1 && lane < 16 && valid_k_17 == 1) ? s_row_1[1] * inv_d_17 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 1] = l_ik_17;
        }
        if (lane == 1) {
            red_smem[1] = inv_d_17;
        }
        float l_jk_135 = __shfl_sync(0xFFFFFFFF, l_ik_17, 2);
        if (lane >= 2 && lane < 16) {
            s_row_1[2] = __fmaf_rn(-l_ik_17, l_jk_135, s_row_1[2]);
        }
        float l_jk_136 = __shfl_sync(0xFFFFFFFF, l_ik_17, 3);
        if (lane >= 3 && lane < 16) {
            s_row_1[3] = __fmaf_rn(-l_ik_17, l_jk_136, s_row_1[3]);
        }
        float l_jk_137 = __shfl_sync(0xFFFFFFFF, l_ik_17, 4);
        if (lane >= 4 && lane < 16) {
            s_row_1[4] = __fmaf_rn(-l_ik_17, l_jk_137, s_row_1[4]);
        }
        float l_jk_138 = __shfl_sync(0xFFFFFFFF, l_ik_17, 5);
        if (lane >= 5 && lane < 16) {
            s_row_1[5] = __fmaf_rn(-l_ik_17, l_jk_138, s_row_1[5]);
        }
        float l_jk_139 = __shfl_sync(0xFFFFFFFF, l_ik_17, 6);
        if (lane >= 6 && lane < 16) {
            s_row_1[6] = __fmaf_rn(-l_ik_17, l_jk_139, s_row_1[6]);
        }
        float l_jk_140 = __shfl_sync(0xFFFFFFFF, l_ik_17, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_17, l_jk_140, s_row_1[7]);
        }
        float l_jk_141 = __shfl_sync(0xFFFFFFFF, l_ik_17, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_17, l_jk_141, s_row_1[8]);
        }
        float l_jk_142 = __shfl_sync(0xFFFFFFFF, l_ik_17, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_17, l_jk_142, s_row_1[9]);
        }
        float l_jk_143 = __shfl_sync(0xFFFFFFFF, l_ik_17, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_17, l_jk_143, s_row_1[10]);
        }
        float l_jk_144 = __shfl_sync(0xFFFFFFFF, l_ik_17, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_17, l_jk_144, s_row_1[11]);
        }
        float l_jk_145 = __shfl_sync(0xFFFFFFFF, l_ik_17, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_17, l_jk_145, s_row_1[12]);
        }
        float l_jk_146 = __shfl_sync(0xFFFFFFFF, l_ik_17, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_17, l_jk_146, s_row_1[13]);
        }
        float l_jk_147 = __shfl_sync(0xFFFFFFFF, l_ik_17, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_17, l_jk_147, s_row_1[14]);
        }
        float l_jk_148 = __shfl_sync(0xFFFFFFFF, l_ik_17, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_17, l_jk_148, s_row_1[15]);
        }
        float piv_18 = __shfl_sync(0xFFFFFFFF, s_row_1[2], 2);
        int valid_k_18 = ((piv_18 > 1e-14f && piv_18 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_136 = rsqrtf(piv_18);
        float inv_d_18 = ((valid_k_18 == 1) ? _rsqrt_136 : 0.0f);
        float l_ik_18 = ((lane >= 2 && lane < 16 && valid_k_18 == 1) ? s_row_1[2] * inv_d_18 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 2] = l_ik_18;
        }
        if (lane == 2) {
            red_smem[2] = inv_d_18;
        }
        float l_jk_149 = __shfl_sync(0xFFFFFFFF, l_ik_18, 3);
        if (lane >= 3 && lane < 16) {
            s_row_1[3] = __fmaf_rn(-l_ik_18, l_jk_149, s_row_1[3]);
        }
        float l_jk_150 = __shfl_sync(0xFFFFFFFF, l_ik_18, 4);
        if (lane >= 4 && lane < 16) {
            s_row_1[4] = __fmaf_rn(-l_ik_18, l_jk_150, s_row_1[4]);
        }
        float l_jk_151 = __shfl_sync(0xFFFFFFFF, l_ik_18, 5);
        if (lane >= 5 && lane < 16) {
            s_row_1[5] = __fmaf_rn(-l_ik_18, l_jk_151, s_row_1[5]);
        }
        float l_jk_152 = __shfl_sync(0xFFFFFFFF, l_ik_18, 6);
        if (lane >= 6 && lane < 16) {
            s_row_1[6] = __fmaf_rn(-l_ik_18, l_jk_152, s_row_1[6]);
        }
        float l_jk_153 = __shfl_sync(0xFFFFFFFF, l_ik_18, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_18, l_jk_153, s_row_1[7]);
        }
        float l_jk_154 = __shfl_sync(0xFFFFFFFF, l_ik_18, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_18, l_jk_154, s_row_1[8]);
        }
        float l_jk_155 = __shfl_sync(0xFFFFFFFF, l_ik_18, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_18, l_jk_155, s_row_1[9]);
        }
        float l_jk_156 = __shfl_sync(0xFFFFFFFF, l_ik_18, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_18, l_jk_156, s_row_1[10]);
        }
        float l_jk_157 = __shfl_sync(0xFFFFFFFF, l_ik_18, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_18, l_jk_157, s_row_1[11]);
        }
        float l_jk_158 = __shfl_sync(0xFFFFFFFF, l_ik_18, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_18, l_jk_158, s_row_1[12]);
        }
        float l_jk_159 = __shfl_sync(0xFFFFFFFF, l_ik_18, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_18, l_jk_159, s_row_1[13]);
        }
        float l_jk_160 = __shfl_sync(0xFFFFFFFF, l_ik_18, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_18, l_jk_160, s_row_1[14]);
        }
        float l_jk_161 = __shfl_sync(0xFFFFFFFF, l_ik_18, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_18, l_jk_161, s_row_1[15]);
        }
        float piv_19 = __shfl_sync(0xFFFFFFFF, s_row_1[3], 3);
        int valid_k_19 = ((piv_19 > 1e-14f && piv_19 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_137 = rsqrtf(piv_19);
        float inv_d_19 = ((valid_k_19 == 1) ? _rsqrt_137 : 0.0f);
        float l_ik_19 = ((lane >= 3 && lane < 16 && valid_k_19 == 1) ? s_row_1[3] * inv_d_19 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 3] = l_ik_19;
        }
        if (lane == 3) {
            red_smem[3] = inv_d_19;
        }
        float l_jk_162 = __shfl_sync(0xFFFFFFFF, l_ik_19, 4);
        if (lane >= 4 && lane < 16) {
            s_row_1[4] = __fmaf_rn(-l_ik_19, l_jk_162, s_row_1[4]);
        }
        float l_jk_163 = __shfl_sync(0xFFFFFFFF, l_ik_19, 5);
        if (lane >= 5 && lane < 16) {
            s_row_1[5] = __fmaf_rn(-l_ik_19, l_jk_163, s_row_1[5]);
        }
        float l_jk_164 = __shfl_sync(0xFFFFFFFF, l_ik_19, 6);
        if (lane >= 6 && lane < 16) {
            s_row_1[6] = __fmaf_rn(-l_ik_19, l_jk_164, s_row_1[6]);
        }
        float l_jk_165 = __shfl_sync(0xFFFFFFFF, l_ik_19, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_19, l_jk_165, s_row_1[7]);
        }
        float l_jk_166 = __shfl_sync(0xFFFFFFFF, l_ik_19, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_19, l_jk_166, s_row_1[8]);
        }
        float l_jk_167 = __shfl_sync(0xFFFFFFFF, l_ik_19, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_19, l_jk_167, s_row_1[9]);
        }
        float l_jk_168 = __shfl_sync(0xFFFFFFFF, l_ik_19, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_19, l_jk_168, s_row_1[10]);
        }
        float l_jk_169 = __shfl_sync(0xFFFFFFFF, l_ik_19, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_19, l_jk_169, s_row_1[11]);
        }
        float l_jk_170 = __shfl_sync(0xFFFFFFFF, l_ik_19, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_19, l_jk_170, s_row_1[12]);
        }
        float l_jk_171 = __shfl_sync(0xFFFFFFFF, l_ik_19, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_19, l_jk_171, s_row_1[13]);
        }
        float l_jk_172 = __shfl_sync(0xFFFFFFFF, l_ik_19, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_19, l_jk_172, s_row_1[14]);
        }
        float l_jk_173 = __shfl_sync(0xFFFFFFFF, l_ik_19, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_19, l_jk_173, s_row_1[15]);
        }
        float piv_20 = __shfl_sync(0xFFFFFFFF, s_row_1[4], 4);
        int valid_k_20 = ((piv_20 > 1e-14f && piv_20 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_138 = rsqrtf(piv_20);
        float inv_d_20 = ((valid_k_20 == 1) ? _rsqrt_138 : 0.0f);
        float l_ik_20 = ((lane >= 4 && lane < 16 && valid_k_20 == 1) ? s_row_1[4] * inv_d_20 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 4] = l_ik_20;
        }
        if (lane == 4) {
            red_smem[4] = inv_d_20;
        }
        float l_jk_174 = __shfl_sync(0xFFFFFFFF, l_ik_20, 5);
        if (lane >= 5 && lane < 16) {
            s_row_1[5] = __fmaf_rn(-l_ik_20, l_jk_174, s_row_1[5]);
        }
        float l_jk_175 = __shfl_sync(0xFFFFFFFF, l_ik_20, 6);
        if (lane >= 6 && lane < 16) {
            s_row_1[6] = __fmaf_rn(-l_ik_20, l_jk_175, s_row_1[6]);
        }
        float l_jk_176 = __shfl_sync(0xFFFFFFFF, l_ik_20, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_20, l_jk_176, s_row_1[7]);
        }
        float l_jk_177 = __shfl_sync(0xFFFFFFFF, l_ik_20, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_20, l_jk_177, s_row_1[8]);
        }
        float l_jk_178 = __shfl_sync(0xFFFFFFFF, l_ik_20, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_20, l_jk_178, s_row_1[9]);
        }
        float l_jk_179 = __shfl_sync(0xFFFFFFFF, l_ik_20, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_20, l_jk_179, s_row_1[10]);
        }
        float l_jk_180 = __shfl_sync(0xFFFFFFFF, l_ik_20, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_20, l_jk_180, s_row_1[11]);
        }
        float l_jk_181 = __shfl_sync(0xFFFFFFFF, l_ik_20, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_20, l_jk_181, s_row_1[12]);
        }
        float l_jk_182 = __shfl_sync(0xFFFFFFFF, l_ik_20, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_20, l_jk_182, s_row_1[13]);
        }
        float l_jk_183 = __shfl_sync(0xFFFFFFFF, l_ik_20, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_20, l_jk_183, s_row_1[14]);
        }
        float l_jk_184 = __shfl_sync(0xFFFFFFFF, l_ik_20, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_20, l_jk_184, s_row_1[15]);
        }
        float piv_21 = __shfl_sync(0xFFFFFFFF, s_row_1[5], 5);
        int valid_k_21 = ((piv_21 > 1e-14f && piv_21 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_139 = rsqrtf(piv_21);
        float inv_d_21 = ((valid_k_21 == 1) ? _rsqrt_139 : 0.0f);
        float l_ik_21 = ((lane >= 5 && lane < 16 && valid_k_21 == 1) ? s_row_1[5] * inv_d_21 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 5] = l_ik_21;
        }
        if (lane == 5) {
            red_smem[5] = inv_d_21;
        }
        float l_jk_185 = __shfl_sync(0xFFFFFFFF, l_ik_21, 6);
        if (lane >= 6 && lane < 16) {
            s_row_1[6] = __fmaf_rn(-l_ik_21, l_jk_185, s_row_1[6]);
        }
        float l_jk_186 = __shfl_sync(0xFFFFFFFF, l_ik_21, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_21, l_jk_186, s_row_1[7]);
        }
        float l_jk_187 = __shfl_sync(0xFFFFFFFF, l_ik_21, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_21, l_jk_187, s_row_1[8]);
        }
        float l_jk_188 = __shfl_sync(0xFFFFFFFF, l_ik_21, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_21, l_jk_188, s_row_1[9]);
        }
        float l_jk_189 = __shfl_sync(0xFFFFFFFF, l_ik_21, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_21, l_jk_189, s_row_1[10]);
        }
        float l_jk_190 = __shfl_sync(0xFFFFFFFF, l_ik_21, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_21, l_jk_190, s_row_1[11]);
        }
        float l_jk_191 = __shfl_sync(0xFFFFFFFF, l_ik_21, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_21, l_jk_191, s_row_1[12]);
        }
        float l_jk_192 = __shfl_sync(0xFFFFFFFF, l_ik_21, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_21, l_jk_192, s_row_1[13]);
        }
        float l_jk_193 = __shfl_sync(0xFFFFFFFF, l_ik_21, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_21, l_jk_193, s_row_1[14]);
        }
        float l_jk_194 = __shfl_sync(0xFFFFFFFF, l_ik_21, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_21, l_jk_194, s_row_1[15]);
        }
        float piv_22 = __shfl_sync(0xFFFFFFFF, s_row_1[6], 6);
        int valid_k_22 = ((piv_22 > 1e-14f && piv_22 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_140 = rsqrtf(piv_22);
        float inv_d_22 = ((valid_k_22 == 1) ? _rsqrt_140 : 0.0f);
        float l_ik_22 = ((lane >= 6 && lane < 16 && valid_k_22 == 1) ? s_row_1[6] * inv_d_22 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 6] = l_ik_22;
        }
        if (lane == 6) {
            red_smem[6] = inv_d_22;
        }
        float l_jk_195 = __shfl_sync(0xFFFFFFFF, l_ik_22, 7);
        if (lane >= 7 && lane < 16) {
            s_row_1[7] = __fmaf_rn(-l_ik_22, l_jk_195, s_row_1[7]);
        }
        float l_jk_196 = __shfl_sync(0xFFFFFFFF, l_ik_22, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_22, l_jk_196, s_row_1[8]);
        }
        float l_jk_197 = __shfl_sync(0xFFFFFFFF, l_ik_22, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_22, l_jk_197, s_row_1[9]);
        }
        float l_jk_198 = __shfl_sync(0xFFFFFFFF, l_ik_22, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_22, l_jk_198, s_row_1[10]);
        }
        float l_jk_199 = __shfl_sync(0xFFFFFFFF, l_ik_22, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_22, l_jk_199, s_row_1[11]);
        }
        float l_jk_200 = __shfl_sync(0xFFFFFFFF, l_ik_22, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_22, l_jk_200, s_row_1[12]);
        }
        float l_jk_201 = __shfl_sync(0xFFFFFFFF, l_ik_22, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_22, l_jk_201, s_row_1[13]);
        }
        float l_jk_202 = __shfl_sync(0xFFFFFFFF, l_ik_22, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_22, l_jk_202, s_row_1[14]);
        }
        float l_jk_203 = __shfl_sync(0xFFFFFFFF, l_ik_22, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_22, l_jk_203, s_row_1[15]);
        }
        float piv_23 = __shfl_sync(0xFFFFFFFF, s_row_1[7], 7);
        int valid_k_23 = ((piv_23 > 1e-14f && piv_23 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_141 = rsqrtf(piv_23);
        float inv_d_23 = ((valid_k_23 == 1) ? _rsqrt_141 : 0.0f);
        float l_ik_23 = ((lane >= 7 && lane < 16 && valid_k_23 == 1) ? s_row_1[7] * inv_d_23 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 7] = l_ik_23;
        }
        if (lane == 7) {
            red_smem[7] = inv_d_23;
        }
        float l_jk_204 = __shfl_sync(0xFFFFFFFF, l_ik_23, 8);
        if (lane >= 8 && lane < 16) {
            s_row_1[8] = __fmaf_rn(-l_ik_23, l_jk_204, s_row_1[8]);
        }
        float l_jk_205 = __shfl_sync(0xFFFFFFFF, l_ik_23, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_23, l_jk_205, s_row_1[9]);
        }
        float l_jk_206 = __shfl_sync(0xFFFFFFFF, l_ik_23, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_23, l_jk_206, s_row_1[10]);
        }
        float l_jk_207 = __shfl_sync(0xFFFFFFFF, l_ik_23, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_23, l_jk_207, s_row_1[11]);
        }
        float l_jk_208 = __shfl_sync(0xFFFFFFFF, l_ik_23, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_23, l_jk_208, s_row_1[12]);
        }
        float l_jk_209 = __shfl_sync(0xFFFFFFFF, l_ik_23, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_23, l_jk_209, s_row_1[13]);
        }
        float l_jk_210 = __shfl_sync(0xFFFFFFFF, l_ik_23, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_23, l_jk_210, s_row_1[14]);
        }
        float l_jk_211 = __shfl_sync(0xFFFFFFFF, l_ik_23, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_23, l_jk_211, s_row_1[15]);
        }
        float piv_24 = __shfl_sync(0xFFFFFFFF, s_row_1[8], 8);
        int valid_k_24 = ((piv_24 > 1e-14f && piv_24 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_142 = rsqrtf(piv_24);
        float inv_d_24 = ((valid_k_24 == 1) ? _rsqrt_142 : 0.0f);
        float l_ik_24 = ((lane >= 8 && lane < 16 && valid_k_24 == 1) ? s_row_1[8] * inv_d_24 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 8] = l_ik_24;
        }
        if (lane == 8) {
            red_smem[8] = inv_d_24;
        }
        float l_jk_212 = __shfl_sync(0xFFFFFFFF, l_ik_24, 9);
        if (lane >= 9 && lane < 16) {
            s_row_1[9] = __fmaf_rn(-l_ik_24, l_jk_212, s_row_1[9]);
        }
        float l_jk_213 = __shfl_sync(0xFFFFFFFF, l_ik_24, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_24, l_jk_213, s_row_1[10]);
        }
        float l_jk_214 = __shfl_sync(0xFFFFFFFF, l_ik_24, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_24, l_jk_214, s_row_1[11]);
        }
        float l_jk_215 = __shfl_sync(0xFFFFFFFF, l_ik_24, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_24, l_jk_215, s_row_1[12]);
        }
        float l_jk_216 = __shfl_sync(0xFFFFFFFF, l_ik_24, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_24, l_jk_216, s_row_1[13]);
        }
        float l_jk_217 = __shfl_sync(0xFFFFFFFF, l_ik_24, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_24, l_jk_217, s_row_1[14]);
        }
        float l_jk_218 = __shfl_sync(0xFFFFFFFF, l_ik_24, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_24, l_jk_218, s_row_1[15]);
        }
        float piv_25 = __shfl_sync(0xFFFFFFFF, s_row_1[9], 9);
        int valid_k_25 = ((piv_25 > 1e-14f && piv_25 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_143 = rsqrtf(piv_25);
        float inv_d_25 = ((valid_k_25 == 1) ? _rsqrt_143 : 0.0f);
        float l_ik_25 = ((lane >= 9 && lane < 16 && valid_k_25 == 1) ? s_row_1[9] * inv_d_25 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 9] = l_ik_25;
        }
        if (lane == 9) {
            red_smem[9] = inv_d_25;
        }
        float l_jk_219 = __shfl_sync(0xFFFFFFFF, l_ik_25, 10);
        if (lane >= 10 && lane < 16) {
            s_row_1[10] = __fmaf_rn(-l_ik_25, l_jk_219, s_row_1[10]);
        }
        float l_jk_220 = __shfl_sync(0xFFFFFFFF, l_ik_25, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_25, l_jk_220, s_row_1[11]);
        }
        float l_jk_221 = __shfl_sync(0xFFFFFFFF, l_ik_25, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_25, l_jk_221, s_row_1[12]);
        }
        float l_jk_222 = __shfl_sync(0xFFFFFFFF, l_ik_25, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_25, l_jk_222, s_row_1[13]);
        }
        float l_jk_223 = __shfl_sync(0xFFFFFFFF, l_ik_25, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_25, l_jk_223, s_row_1[14]);
        }
        float l_jk_224 = __shfl_sync(0xFFFFFFFF, l_ik_25, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_25, l_jk_224, s_row_1[15]);
        }
        float piv_26 = __shfl_sync(0xFFFFFFFF, s_row_1[10], 10);
        int valid_k_26 = ((piv_26 > 1e-14f && piv_26 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_144 = rsqrtf(piv_26);
        float inv_d_26 = ((valid_k_26 == 1) ? _rsqrt_144 : 0.0f);
        float l_ik_26 = ((lane >= 10 && lane < 16 && valid_k_26 == 1) ? s_row_1[10] * inv_d_26 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 10] = l_ik_26;
        }
        if (lane == 10) {
            red_smem[10] = inv_d_26;
        }
        float l_jk_225 = __shfl_sync(0xFFFFFFFF, l_ik_26, 11);
        if (lane >= 11 && lane < 16) {
            s_row_1[11] = __fmaf_rn(-l_ik_26, l_jk_225, s_row_1[11]);
        }
        float l_jk_226 = __shfl_sync(0xFFFFFFFF, l_ik_26, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_26, l_jk_226, s_row_1[12]);
        }
        float l_jk_227 = __shfl_sync(0xFFFFFFFF, l_ik_26, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_26, l_jk_227, s_row_1[13]);
        }
        float l_jk_228 = __shfl_sync(0xFFFFFFFF, l_ik_26, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_26, l_jk_228, s_row_1[14]);
        }
        float l_jk_229 = __shfl_sync(0xFFFFFFFF, l_ik_26, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_26, l_jk_229, s_row_1[15]);
        }
        float piv_27 = __shfl_sync(0xFFFFFFFF, s_row_1[11], 11);
        int valid_k_27 = ((piv_27 > 1e-14f && piv_27 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_145 = rsqrtf(piv_27);
        float inv_d_27 = ((valid_k_27 == 1) ? _rsqrt_145 : 0.0f);
        float l_ik_27 = ((lane >= 11 && lane < 16 && valid_k_27 == 1) ? s_row_1[11] * inv_d_27 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 11] = l_ik_27;
        }
        if (lane == 11) {
            red_smem[11] = inv_d_27;
        }
        float l_jk_230 = __shfl_sync(0xFFFFFFFF, l_ik_27, 12);
        if (lane >= 12 && lane < 16) {
            s_row_1[12] = __fmaf_rn(-l_ik_27, l_jk_230, s_row_1[12]);
        }
        float l_jk_231 = __shfl_sync(0xFFFFFFFF, l_ik_27, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_27, l_jk_231, s_row_1[13]);
        }
        float l_jk_232 = __shfl_sync(0xFFFFFFFF, l_ik_27, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_27, l_jk_232, s_row_1[14]);
        }
        float l_jk_233 = __shfl_sync(0xFFFFFFFF, l_ik_27, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_27, l_jk_233, s_row_1[15]);
        }
        float piv_28 = __shfl_sync(0xFFFFFFFF, s_row_1[12], 12);
        int valid_k_28 = ((piv_28 > 1e-14f && piv_28 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_146 = rsqrtf(piv_28);
        float inv_d_28 = ((valid_k_28 == 1) ? _rsqrt_146 : 0.0f);
        float l_ik_28 = ((lane >= 12 && lane < 16 && valid_k_28 == 1) ? s_row_1[12] * inv_d_28 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 12] = l_ik_28;
        }
        if (lane == 12) {
            red_smem[12] = inv_d_28;
        }
        float l_jk_234 = __shfl_sync(0xFFFFFFFF, l_ik_28, 13);
        if (lane >= 13 && lane < 16) {
            s_row_1[13] = __fmaf_rn(-l_ik_28, l_jk_234, s_row_1[13]);
        }
        float l_jk_235 = __shfl_sync(0xFFFFFFFF, l_ik_28, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_28, l_jk_235, s_row_1[14]);
        }
        float l_jk_236 = __shfl_sync(0xFFFFFFFF, l_ik_28, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_28, l_jk_236, s_row_1[15]);
        }
        float piv_29 = __shfl_sync(0xFFFFFFFF, s_row_1[13], 13);
        int valid_k_29 = ((piv_29 > 1e-14f && piv_29 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_147 = rsqrtf(piv_29);
        float inv_d_29 = ((valid_k_29 == 1) ? _rsqrt_147 : 0.0f);
        float l_ik_29 = ((lane >= 13 && lane < 16 && valid_k_29 == 1) ? s_row_1[13] * inv_d_29 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 13] = l_ik_29;
        }
        if (lane == 13) {
            red_smem[13] = inv_d_29;
        }
        float l_jk_237 = __shfl_sync(0xFFFFFFFF, l_ik_29, 14);
        if (lane >= 14 && lane < 16) {
            s_row_1[14] = __fmaf_rn(-l_ik_29, l_jk_237, s_row_1[14]);
        }
        float l_jk_238 = __shfl_sync(0xFFFFFFFF, l_ik_29, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_29, l_jk_238, s_row_1[15]);
        }
        float piv_30 = __shfl_sync(0xFFFFFFFF, s_row_1[14], 14);
        int valid_k_30 = ((piv_30 > 1e-14f && piv_30 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_148 = rsqrtf(piv_30);
        float inv_d_30 = ((valid_k_30 == 1) ? _rsqrt_148 : 0.0f);
        float l_ik_30 = ((lane >= 14 && lane < 16 && valid_k_30 == 1) ? s_row_1[14] * inv_d_30 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 14] = l_ik_30;
        }
        if (lane == 14) {
            red_smem[14] = inv_d_30;
        }
        float l_jk_239 = __shfl_sync(0xFFFFFFFF, l_ik_30, 15);
        if (lane >= 15 && lane < 16) {
            s_row_1[15] = __fmaf_rn(-l_ik_30, l_jk_239, s_row_1[15]);
        }
        float piv_31 = __shfl_sync(0xFFFFFFFF, s_row_1[15], 15);
        int valid_k_31 = ((piv_31 > 1e-14f && piv_31 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_149 = rsqrtf(piv_31);
        float inv_d_31 = ((valid_k_31 == 1) ? _rsqrt_149 : 0.0f);
        float l_ik_31 = ((lane >= 15 && lane < 16 && valid_k_31 == 1) ? s_row_1[15] * inv_d_31 : 0.0f);
        if (lane < 16) {
            s_smem[lane * 17 + 15] = l_ik_31;
        }
        if (lane == 15) {
            red_smem[15] = inv_d_31;
        }
    }
    __syncthreads();
    if (tid < 64) {
        alignas(8) float b_row_1[16];
        int y_row_off_1 = tid * 17;
        float val_16 = y_smem[y_row_off_1];
        int l_off_16 = 0;
        float bj_16 = val_16 * red_smem[0];
        b_row_1[0] = bj_16;
        b_smem[y_row_off_1] = bj_16;
        float val_17 = y_smem[y_row_off_1 + 1];
        int l_off_17 = 17;
        val_17 = __fmaf_rn(-s_smem[l_off_17], b_row_1[0], val_17);
        float bj_17 = val_17 * red_smem[1];
        b_row_1[1] = bj_17;
        b_smem[y_row_off_1 + 1] = bj_17;
        float val_18 = y_smem[y_row_off_1 + 2];
        int l_off_18 = 34;
        val_18 = __fmaf_rn(-s_smem[l_off_18], b_row_1[0], val_18);
        val_18 = __fmaf_rn(-s_smem[l_off_18 + 1], b_row_1[1], val_18);
        float bj_18 = val_18 * red_smem[2];
        b_row_1[2] = bj_18;
        b_smem[y_row_off_1 + 2] = bj_18;
        float val_19 = y_smem[y_row_off_1 + 3];
        int l_off_19 = 51;
        val_19 = __fmaf_rn(-s_smem[l_off_19], b_row_1[0], val_19);
        val_19 = __fmaf_rn(-s_smem[l_off_19 + 1], b_row_1[1], val_19);
        val_19 = __fmaf_rn(-s_smem[l_off_19 + 2], b_row_1[2], val_19);
        float bj_19 = val_19 * red_smem[3];
        b_row_1[3] = bj_19;
        b_smem[y_row_off_1 + 3] = bj_19;
        float val_20 = y_smem[y_row_off_1 + 4];
        int l_off_20 = 68;
        val_20 = __fmaf_rn(-s_smem[l_off_20], b_row_1[0], val_20);
        val_20 = __fmaf_rn(-s_smem[l_off_20 + 1], b_row_1[1], val_20);
        val_20 = __fmaf_rn(-s_smem[l_off_20 + 2], b_row_1[2], val_20);
        val_20 = __fmaf_rn(-s_smem[l_off_20 + 3], b_row_1[3], val_20);
        float bj_20 = val_20 * red_smem[4];
        b_row_1[4] = bj_20;
        b_smem[y_row_off_1 + 4] = bj_20;
        float val_21 = y_smem[y_row_off_1 + 5];
        int l_off_21 = 85;
        val_21 = __fmaf_rn(-s_smem[l_off_21], b_row_1[0], val_21);
        val_21 = __fmaf_rn(-s_smem[l_off_21 + 1], b_row_1[1], val_21);
        val_21 = __fmaf_rn(-s_smem[l_off_21 + 2], b_row_1[2], val_21);
        val_21 = __fmaf_rn(-s_smem[l_off_21 + 3], b_row_1[3], val_21);
        val_21 = __fmaf_rn(-s_smem[l_off_21 + 4], b_row_1[4], val_21);
        float bj_21 = val_21 * red_smem[5];
        b_row_1[5] = bj_21;
        b_smem[y_row_off_1 + 5] = bj_21;
        float val_22 = y_smem[y_row_off_1 + 6];
        int l_off_22 = 102;
        val_22 = __fmaf_rn(-s_smem[l_off_22], b_row_1[0], val_22);
        val_22 = __fmaf_rn(-s_smem[l_off_22 + 1], b_row_1[1], val_22);
        val_22 = __fmaf_rn(-s_smem[l_off_22 + 2], b_row_1[2], val_22);
        val_22 = __fmaf_rn(-s_smem[l_off_22 + 3], b_row_1[3], val_22);
        val_22 = __fmaf_rn(-s_smem[l_off_22 + 4], b_row_1[4], val_22);
        val_22 = __fmaf_rn(-s_smem[l_off_22 + 5], b_row_1[5], val_22);
        float bj_22 = val_22 * red_smem[6];
        b_row_1[6] = bj_22;
        b_smem[y_row_off_1 + 6] = bj_22;
        float val_23 = y_smem[y_row_off_1 + 7];
        int l_off_23 = 119;
        val_23 = __fmaf_rn(-s_smem[l_off_23], b_row_1[0], val_23);
        val_23 = __fmaf_rn(-s_smem[l_off_23 + 1], b_row_1[1], val_23);
        val_23 = __fmaf_rn(-s_smem[l_off_23 + 2], b_row_1[2], val_23);
        val_23 = __fmaf_rn(-s_smem[l_off_23 + 3], b_row_1[3], val_23);
        val_23 = __fmaf_rn(-s_smem[l_off_23 + 4], b_row_1[4], val_23);
        val_23 = __fmaf_rn(-s_smem[l_off_23 + 5], b_row_1[5], val_23);
        val_23 = __fmaf_rn(-s_smem[l_off_23 + 6], b_row_1[6], val_23);
        float bj_23 = val_23 * red_smem[7];
        b_row_1[7] = bj_23;
        b_smem[y_row_off_1 + 7] = bj_23;
        float val_24 = y_smem[y_row_off_1 + 8];
        int l_off_24 = 136;
        val_24 = __fmaf_rn(-s_smem[l_off_24], b_row_1[0], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 1], b_row_1[1], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 2], b_row_1[2], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 3], b_row_1[3], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 4], b_row_1[4], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 5], b_row_1[5], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 6], b_row_1[6], val_24);
        val_24 = __fmaf_rn(-s_smem[l_off_24 + 7], b_row_1[7], val_24);
        float bj_24 = val_24 * red_smem[8];
        b_row_1[8] = bj_24;
        b_smem[y_row_off_1 + 8] = bj_24;
        float val_25 = y_smem[y_row_off_1 + 9];
        int l_off_25 = 153;
        val_25 = __fmaf_rn(-s_smem[l_off_25], b_row_1[0], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 1], b_row_1[1], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 2], b_row_1[2], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 3], b_row_1[3], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 4], b_row_1[4], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 5], b_row_1[5], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 6], b_row_1[6], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 7], b_row_1[7], val_25);
        val_25 = __fmaf_rn(-s_smem[l_off_25 + 8], b_row_1[8], val_25);
        float bj_25 = val_25 * red_smem[9];
        b_row_1[9] = bj_25;
        b_smem[y_row_off_1 + 9] = bj_25;
        float val_26 = y_smem[y_row_off_1 + 10];
        int l_off_26 = 170;
        val_26 = __fmaf_rn(-s_smem[l_off_26], b_row_1[0], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 1], b_row_1[1], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 2], b_row_1[2], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 3], b_row_1[3], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 4], b_row_1[4], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 5], b_row_1[5], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 6], b_row_1[6], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 7], b_row_1[7], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 8], b_row_1[8], val_26);
        val_26 = __fmaf_rn(-s_smem[l_off_26 + 9], b_row_1[9], val_26);
        float bj_26 = val_26 * red_smem[10];
        b_row_1[10] = bj_26;
        b_smem[y_row_off_1 + 10] = bj_26;
        float val_27 = y_smem[y_row_off_1 + 11];
        int l_off_27 = 187;
        val_27 = __fmaf_rn(-s_smem[l_off_27], b_row_1[0], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 1], b_row_1[1], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 2], b_row_1[2], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 3], b_row_1[3], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 4], b_row_1[4], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 5], b_row_1[5], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 6], b_row_1[6], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 7], b_row_1[7], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 8], b_row_1[8], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 9], b_row_1[9], val_27);
        val_27 = __fmaf_rn(-s_smem[l_off_27 + 10], b_row_1[10], val_27);
        float bj_27 = val_27 * red_smem[11];
        b_row_1[11] = bj_27;
        b_smem[y_row_off_1 + 11] = bj_27;
        float val_28 = y_smem[y_row_off_1 + 12];
        int l_off_28 = 204;
        val_28 = __fmaf_rn(-s_smem[l_off_28], b_row_1[0], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 1], b_row_1[1], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 2], b_row_1[2], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 3], b_row_1[3], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 4], b_row_1[4], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 5], b_row_1[5], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 6], b_row_1[6], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 7], b_row_1[7], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 8], b_row_1[8], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 9], b_row_1[9], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 10], b_row_1[10], val_28);
        val_28 = __fmaf_rn(-s_smem[l_off_28 + 11], b_row_1[11], val_28);
        float bj_28 = val_28 * red_smem[12];
        b_row_1[12] = bj_28;
        b_smem[y_row_off_1 + 12] = bj_28;
        float val_29 = y_smem[y_row_off_1 + 13];
        int l_off_29 = 221;
        val_29 = __fmaf_rn(-s_smem[l_off_29], b_row_1[0], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 1], b_row_1[1], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 2], b_row_1[2], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 3], b_row_1[3], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 4], b_row_1[4], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 5], b_row_1[5], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 6], b_row_1[6], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 7], b_row_1[7], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 8], b_row_1[8], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 9], b_row_1[9], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 10], b_row_1[10], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 11], b_row_1[11], val_29);
        val_29 = __fmaf_rn(-s_smem[l_off_29 + 12], b_row_1[12], val_29);
        float bj_29 = val_29 * red_smem[13];
        b_row_1[13] = bj_29;
        b_smem[y_row_off_1 + 13] = bj_29;
        float val_30 = y_smem[y_row_off_1 + 14];
        int l_off_30 = 238;
        val_30 = __fmaf_rn(-s_smem[l_off_30], b_row_1[0], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 1], b_row_1[1], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 2], b_row_1[2], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 3], b_row_1[3], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 4], b_row_1[4], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 5], b_row_1[5], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 6], b_row_1[6], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 7], b_row_1[7], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 8], b_row_1[8], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 9], b_row_1[9], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 10], b_row_1[10], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 11], b_row_1[11], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 12], b_row_1[12], val_30);
        val_30 = __fmaf_rn(-s_smem[l_off_30 + 13], b_row_1[13], val_30);
        float bj_30 = val_30 * red_smem[14];
        b_row_1[14] = bj_30;
        b_smem[y_row_off_1 + 14] = bj_30;
        float val_31 = y_smem[y_row_off_1 + 15];
        int l_off_31 = 255;
        val_31 = __fmaf_rn(-s_smem[l_off_31], b_row_1[0], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 1], b_row_1[1], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 2], b_row_1[2], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 3], b_row_1[3], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 4], b_row_1[4], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 5], b_row_1[5], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 6], b_row_1[6], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 7], b_row_1[7], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 8], b_row_1[8], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 9], b_row_1[9], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 10], b_row_1[10], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 11], b_row_1[11], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 12], b_row_1[12], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 13], b_row_1[13], val_31);
        val_31 = __fmaf_rn(-s_smem[l_off_31 + 14], b_row_1[14], val_31);
        float bj_31 = val_31 * red_smem[15];
        b_row_1[15] = bj_31;
        b_smem[y_row_off_1 + 15] = bj_31;
    }
    __syncthreads();
    int out_head = bh_kv * 64 * 16;
    int lin_b_8 = tid;
    int row_h_8 = lin_b_8 / 16;
    int col_j_8 = lin_b_8 % 16;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_8)) + (0)) = b_smem[row_h_8 * 17 + col_j_8];
    int lin_b_9 = tid + 256;
    int row_h_9 = lin_b_9 / 16;
    int col_j_9 = lin_b_9 % 16;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_9)) + (0)) = b_smem[row_h_9 * 17 + col_j_9];
    int lin_b_10 = tid + 512;
    int row_h_10 = lin_b_10 / 16;
    int col_j_10 = lin_b_10 % 16;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_10)) + (0)) = b_smem[row_h_10 * 17 + col_j_10];
    int lin_b_11 = tid + 768;
    int row_h_11 = lin_b_11 / 16;
    int col_j_11 = lin_b_11 % 16;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_11)) + (0)) = b_smem[row_h_11 * 17 + col_j_11];
}

} // extern "C"
