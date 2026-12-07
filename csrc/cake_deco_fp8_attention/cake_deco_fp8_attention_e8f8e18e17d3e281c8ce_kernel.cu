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
    alignas(8) float mload_0[4];
    {
        float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e) + 0);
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
        float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e + 4) + 0);
        mload_1[0 + 0] = _v4.x;
        mload_1[0 + 1] = _v4.y;
        mload_1[0 + 2] = _v4.z;
        mload_1[0 + 3] = _v4.w;
    }
    mk[4] = mload_1[0];
    mk[5] = mload_1[1];
    mk[6] = mload_1[2];
    mk[7] = mload_1[3];
    alignas(8) float mload_2[4];
    {
        float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e + 8) + 0);
        mload_2[0 + 0] = _v4.x;
        mload_2[0 + 1] = _v4.y;
        mload_2[0 + 2] = _v4.z;
        mload_2[0 + 3] = _v4.w;
    }
    mk[8] = mload_2[0];
    mk[9] = mload_2[1];
    mk[10] = mload_2[2];
    mk[11] = mload_2[3];
    alignas(8) float mload_3[4];
    {
        float4 _v4 = *reinterpret_cast<const float4*>(mean_k + (bh_kv * 128 + col_e + 12) + 0);
        mload_3[0 + 0] = _v4.x;
        mload_3[0 + 1] = _v4.y;
        mload_3[0 + 2] = _v4.z;
        mload_3[0 + 3] = _v4.w;
    }
    mk[12] = mload_3[0];
    mk[13] = mload_3[1];
    mk[14] = mload_3[2];
    mk[15] = mload_3[3];
    int q_batch_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + col_e;
    int k_batch_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + col_e;
    long long tot_rows = (long long)s_q * (long long)group;
    int n_s = ((tot_rows < 64ll) ? (int)tot_rows : 64);
    alignas(8) float g_acc[64];
    alignas(8) float tmp[16];
    alignas(8) float row_buf[16];
    alignas(8) float a_reg[8];
    alignas(8) float b_reg[8];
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
    g_acc[16] = 0.0f;
    g_acc[17] = 0.0f;
    g_acc[18] = 0.0f;
    g_acc[19] = 0.0f;
    g_acc[20] = 0.0f;
    g_acc[21] = 0.0f;
    g_acc[22] = 0.0f;
    g_acc[23] = 0.0f;
    g_acc[24] = 0.0f;
    g_acc[25] = 0.0f;
    g_acc[26] = 0.0f;
    g_acc[27] = 0.0f;
    g_acc[28] = 0.0f;
    g_acc[29] = 0.0f;
    g_acc[30] = 0.0f;
    g_acc[31] = 0.0f;
    g_acc[32] = 0.0f;
    g_acc[33] = 0.0f;
    g_acc[34] = 0.0f;
    g_acc[35] = 0.0f;
    g_acc[36] = 0.0f;
    g_acc[37] = 0.0f;
    g_acc[38] = 0.0f;
    g_acc[39] = 0.0f;
    g_acc[40] = 0.0f;
    g_acc[41] = 0.0f;
    g_acc[42] = 0.0f;
    g_acc[43] = 0.0f;
    g_acc[44] = 0.0f;
    g_acc[45] = 0.0f;
    g_acc[46] = 0.0f;
    g_acc[47] = 0.0f;
    g_acc[48] = 0.0f;
    g_acc[49] = 0.0f;
    g_acc[50] = 0.0f;
    g_acc[51] = 0.0f;
    g_acc[52] = 0.0f;
    g_acc[53] = 0.0f;
    g_acc[54] = 0.0f;
    g_acc[55] = 0.0f;
    g_acc[56] = 0.0f;
    g_acc[57] = 0.0f;
    g_acc[58] = 0.0f;
    g_acc[59] = 0.0f;
    g_acc[60] = 0.0f;
    g_acc[61] = 0.0f;
    g_acc[62] = 0.0f;
    g_acc[63] = 0.0f;
    for (int ch = 0; ch < 1; ch++) {
        int r_idx_0 = ch * 64 + trow;
        int valid_0 = ((r_idx_0 < n_s) ? 1 : 0);
        long long lin_0 = ((valid_0 == 1) ? (long long)r_idx_0 * tot_rows / (long long)n_s : 0ll);
        int gh_0 = h_kv * group + (int)(lin_0 % (long long)group);
        int tok_0 = (int)(lin_0 / (long long)group);
        alignas(8) float vload_0[16];
        if (valid_0 == 1) {
            {
                const uint4* _vptr_4 = reinterpret_cast<const uint4*>(Q + (q_batch_base + gh_0 * q_stride_h + tok_0 * q_stride_s) + 0);
                uint4 _vld_4[2];
                #pragma unroll
                for (int _blk = 0; _blk < 2; _blk++) {
                    _vld_4[_blk] = _vptr_4[_blk];
                    uint32_t* _vpairs_4 = reinterpret_cast<uint32_t*>(&_vld_4[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_0[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_4[_pair]) << 16);
                        (&vload_0[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_4[_pair]) & 0xffff0000u);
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
            row_buf[8] = vload_0[8];
            row_buf[9] = vload_0[9];
            row_buf[10] = vload_0[10];
            row_buf[11] = vload_0[11];
            row_buf[12] = vload_0[12];
            row_buf[13] = vload_0[13];
            row_buf[14] = vload_0[14];
            row_buf[15] = vload_0[15];
        } else {
            row_buf[0] = 0.0f;
            row_buf[1] = 0.0f;
            row_buf[2] = 0.0f;
            row_buf[3] = 0.0f;
            row_buf[4] = 0.0f;
            row_buf[5] = 0.0f;
            row_buf[6] = 0.0f;
            row_buf[7] = 0.0f;
            row_buf[8] = 0.0f;
            row_buf[9] = 0.0f;
            row_buf[10] = 0.0f;
            row_buf[11] = 0.0f;
            row_buf[12] = 0.0f;
            row_buf[13] = 0.0f;
            row_buf[14] = 0.0f;
            row_buf[15] = 0.0f;
        }
        row_buf[0] = row_buf[0] * (sgn_hi * 0.088388346f);
        row_buf[1] = row_buf[1] * (sgn_hi * -0.088388346f);
        row_buf[2] = row_buf[2] * (sgn_hi * 0.088388346f);
        row_buf[3] = row_buf[3] * (sgn_hi * 0.088388346f);
        row_buf[4] = row_buf[4] * (sgn_hi * -0.088388346f);
        row_buf[5] = row_buf[5] * (sgn_hi * 0.088388346f);
        row_buf[6] = row_buf[6] * (sgn_hi * -0.088388346f);
        row_buf[7] = row_buf[7] * (sgn_hi * -0.088388346f);
        row_buf[8] = row_buf[8] * (sgn_hi * 0.088388346f);
        row_buf[9] = row_buf[9] * (sgn_hi * 0.088388346f);
        row_buf[10] = row_buf[10] * (sgn_hi * -0.088388346f);
        row_buf[11] = row_buf[11] * (sgn_hi * 0.088388346f);
        row_buf[12] = row_buf[12] * (sgn_hi * -0.088388346f);
        row_buf[13] = row_buf[13] * (sgn_hi * -0.088388346f);
        row_buf[14] = row_buf[14] * (sgn_hi * 0.088388346f);
        row_buf[15] = row_buf[15] * (sgn_hi * -0.088388346f);
        tmp[0] = row_buf[0] + row_buf[1];
        tmp[1] = row_buf[0] - row_buf[1];
        tmp[2] = row_buf[2] + row_buf[3];
        tmp[3] = row_buf[2] - row_buf[3];
        tmp[4] = row_buf[4] + row_buf[5];
        tmp[5] = row_buf[4] - row_buf[5];
        tmp[6] = row_buf[6] + row_buf[7];
        tmp[7] = row_buf[6] - row_buf[7];
        tmp[8] = row_buf[8] + row_buf[9];
        tmp[9] = row_buf[8] - row_buf[9];
        tmp[10] = row_buf[10] + row_buf[11];
        tmp[11] = row_buf[10] - row_buf[11];
        tmp[12] = row_buf[12] + row_buf[13];
        tmp[13] = row_buf[12] - row_buf[13];
        tmp[14] = row_buf[14] + row_buf[15];
        tmp[15] = row_buf[14] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        tmp[0] = row_buf[0] + row_buf[2];
        tmp[1] = row_buf[1] + row_buf[3];
        tmp[2] = row_buf[0] - row_buf[2];
        tmp[3] = row_buf[1] - row_buf[3];
        tmp[4] = row_buf[4] + row_buf[6];
        tmp[5] = row_buf[5] + row_buf[7];
        tmp[6] = row_buf[4] - row_buf[6];
        tmp[7] = row_buf[5] - row_buf[7];
        tmp[8] = row_buf[8] + row_buf[10];
        tmp[9] = row_buf[9] + row_buf[11];
        tmp[10] = row_buf[8] - row_buf[10];
        tmp[11] = row_buf[9] - row_buf[11];
        tmp[12] = row_buf[12] + row_buf[14];
        tmp[13] = row_buf[13] + row_buf[15];
        tmp[14] = row_buf[12] - row_buf[14];
        tmp[15] = row_buf[13] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        tmp[0] = row_buf[0] + row_buf[4];
        tmp[1] = row_buf[1] + row_buf[5];
        tmp[2] = row_buf[2] + row_buf[6];
        tmp[3] = row_buf[3] + row_buf[7];
        tmp[4] = row_buf[0] - row_buf[4];
        tmp[5] = row_buf[1] - row_buf[5];
        tmp[6] = row_buf[2] - row_buf[6];
        tmp[7] = row_buf[3] - row_buf[7];
        tmp[8] = row_buf[8] + row_buf[12];
        tmp[9] = row_buf[9] + row_buf[13];
        tmp[10] = row_buf[10] + row_buf[14];
        tmp[11] = row_buf[11] + row_buf[15];
        tmp[12] = row_buf[8] - row_buf[12];
        tmp[13] = row_buf[9] - row_buf[13];
        tmp[14] = row_buf[10] - row_buf[14];
        tmp[15] = row_buf[11] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        tmp[0] = row_buf[0] + row_buf[8];
        tmp[1] = row_buf[1] + row_buf[9];
        tmp[2] = row_buf[2] + row_buf[10];
        tmp[3] = row_buf[3] + row_buf[11];
        tmp[4] = row_buf[4] + row_buf[12];
        tmp[5] = row_buf[5] + row_buf[13];
        tmp[6] = row_buf[6] + row_buf[14];
        tmp[7] = row_buf[7] + row_buf[15];
        tmp[8] = row_buf[0] - row_buf[8];
        tmp[9] = row_buf[1] - row_buf[9];
        tmp[10] = row_buf[2] - row_buf[10];
        tmp[11] = row_buf[3] - row_buf[11];
        tmp[12] = row_buf[4] - row_buf[12];
        tmp[13] = row_buf[5] - row_buf[13];
        tmp[14] = row_buf[6] - row_buf[14];
        tmp[15] = row_buf[7] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
        tmp[0] = _shfl_xor_sync_5;
        float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
        tmp[1] = _shfl_xor_sync_6;
        float _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
        tmp[2] = _shfl_xor_sync_7;
        float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
        tmp[3] = _shfl_xor_sync_8;
        float _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
        tmp[4] = _shfl_xor_sync_9;
        float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
        tmp[5] = _shfl_xor_sync_10;
        float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
        tmp[6] = _shfl_xor_sync_11;
        float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
        tmp[7] = _shfl_xor_sync_12;
        float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, row_buf[8], 1);
        tmp[8] = _shfl_xor_sync_13;
        float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, row_buf[9], 1);
        tmp[9] = _shfl_xor_sync_14;
        float _shfl_xor_sync_15 = __shfl_xor_sync(0xFFFFFFFF, row_buf[10], 1);
        tmp[10] = _shfl_xor_sync_15;
        float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, row_buf[11], 1);
        tmp[11] = _shfl_xor_sync_16;
        float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, row_buf[12], 1);
        tmp[12] = _shfl_xor_sync_17;
        float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, row_buf[13], 1);
        tmp[13] = _shfl_xor_sync_18;
        float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, row_buf[14], 1);
        tmp[14] = _shfl_xor_sync_19;
        float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, row_buf[15], 1);
        tmp[15] = _shfl_xor_sync_20;
        row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        row_buf[8] = (((sub & 1) == 1) ? tmp[8] - row_buf[8] : row_buf[8] + tmp[8]);
        row_buf[9] = (((sub & 1) == 1) ? tmp[9] - row_buf[9] : row_buf[9] + tmp[9]);
        row_buf[10] = (((sub & 1) == 1) ? tmp[10] - row_buf[10] : row_buf[10] + tmp[10]);
        row_buf[11] = (((sub & 1) == 1) ? tmp[11] - row_buf[11] : row_buf[11] + tmp[11]);
        row_buf[12] = (((sub & 1) == 1) ? tmp[12] - row_buf[12] : row_buf[12] + tmp[12]);
        row_buf[13] = (((sub & 1) == 1) ? tmp[13] - row_buf[13] : row_buf[13] + tmp[13]);
        row_buf[14] = (((sub & 1) == 1) ? tmp[14] - row_buf[14] : row_buf[14] + tmp[14]);
        row_buf[15] = (((sub & 1) == 1) ? tmp[15] - row_buf[15] : row_buf[15] + tmp[15]);
        float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
        tmp[0] = _shfl_xor_sync_21;
        float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
        tmp[1] = _shfl_xor_sync_22;
        float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
        tmp[2] = _shfl_xor_sync_23;
        float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
        tmp[3] = _shfl_xor_sync_24;
        float _shfl_xor_sync_25 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
        tmp[4] = _shfl_xor_sync_25;
        float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
        tmp[5] = _shfl_xor_sync_26;
        float _shfl_xor_sync_27 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
        tmp[6] = _shfl_xor_sync_27;
        float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
        tmp[7] = _shfl_xor_sync_28;
        float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, row_buf[8], 2);
        tmp[8] = _shfl_xor_sync_29;
        float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, row_buf[9], 2);
        tmp[9] = _shfl_xor_sync_30;
        float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, row_buf[10], 2);
        tmp[10] = _shfl_xor_sync_31;
        float _shfl_xor_sync_32 = __shfl_xor_sync(0xFFFFFFFF, row_buf[11], 2);
        tmp[11] = _shfl_xor_sync_32;
        float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, row_buf[12], 2);
        tmp[12] = _shfl_xor_sync_33;
        float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, row_buf[13], 2);
        tmp[13] = _shfl_xor_sync_34;
        float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, row_buf[14], 2);
        tmp[14] = _shfl_xor_sync_35;
        float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, row_buf[15], 2);
        tmp[15] = _shfl_xor_sync_36;
        row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        row_buf[8] = (((sub >> 1 & 1) == 1) ? tmp[8] - row_buf[8] : row_buf[8] + tmp[8]);
        row_buf[9] = (((sub >> 1 & 1) == 1) ? tmp[9] - row_buf[9] : row_buf[9] + tmp[9]);
        row_buf[10] = (((sub >> 1 & 1) == 1) ? tmp[10] - row_buf[10] : row_buf[10] + tmp[10]);
        row_buf[11] = (((sub >> 1 & 1) == 1) ? tmp[11] - row_buf[11] : row_buf[11] + tmp[11]);
        row_buf[12] = (((sub >> 1 & 1) == 1) ? tmp[12] - row_buf[12] : row_buf[12] + tmp[12]);
        row_buf[13] = (((sub >> 1 & 1) == 1) ? tmp[13] - row_buf[13] : row_buf[13] + tmp[13]);
        row_buf[14] = (((sub >> 1 & 1) == 1) ? tmp[14] - row_buf[14] : row_buf[14] + tmp[14]);
        row_buf[15] = (((sub >> 1 & 1) == 1) ? tmp[15] - row_buf[15] : row_buf[15] + tmp[15]);
        float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
        tmp[0] = _shfl_xor_sync_37;
        float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
        tmp[1] = _shfl_xor_sync_38;
        float _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
        tmp[2] = _shfl_xor_sync_39;
        float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
        tmp[3] = _shfl_xor_sync_40;
        float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
        tmp[4] = _shfl_xor_sync_41;
        float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
        tmp[5] = _shfl_xor_sync_42;
        float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
        tmp[6] = _shfl_xor_sync_43;
        float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
        tmp[7] = _shfl_xor_sync_44;
        float _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, row_buf[8], 4);
        tmp[8] = _shfl_xor_sync_45;
        float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, row_buf[9], 4);
        tmp[9] = _shfl_xor_sync_46;
        float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, row_buf[10], 4);
        tmp[10] = _shfl_xor_sync_47;
        float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, row_buf[11], 4);
        tmp[11] = _shfl_xor_sync_48;
        float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, row_buf[12], 4);
        tmp[12] = _shfl_xor_sync_49;
        float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, row_buf[13], 4);
        tmp[13] = _shfl_xor_sync_50;
        float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, row_buf[14], 4);
        tmp[14] = _shfl_xor_sync_51;
        float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, row_buf[15], 4);
        tmp[15] = _shfl_xor_sync_52;
        row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        row_buf[8] = (((sub >> 2 & 1) == 1) ? tmp[8] - row_buf[8] : row_buf[8] + tmp[8]);
        row_buf[9] = (((sub >> 2 & 1) == 1) ? tmp[9] - row_buf[9] : row_buf[9] + tmp[9]);
        row_buf[10] = (((sub >> 2 & 1) == 1) ? tmp[10] - row_buf[10] : row_buf[10] + tmp[10]);
        row_buf[11] = (((sub >> 2 & 1) == 1) ? tmp[11] - row_buf[11] : row_buf[11] + tmp[11]);
        row_buf[12] = (((sub >> 2 & 1) == 1) ? tmp[12] - row_buf[12] : row_buf[12] + tmp[12]);
        row_buf[13] = (((sub >> 2 & 1) == 1) ? tmp[13] - row_buf[13] : row_buf[13] + tmp[13]);
        row_buf[14] = (((sub >> 2 & 1) == 1) ? tmp[14] - row_buf[14] : row_buf[14] + tmp[14]);
        row_buf[15] = (((sub >> 2 & 1) == 1) ? tmp[15] - row_buf[15] : row_buf[15] + tmp[15]);
        x_smem[trow * 128 + col_e] = ((valid_0 == 1) ? row_buf[0] : 0.0f);
        x_smem[trow * 128 + col_e + 1] = ((valid_0 == 1) ? row_buf[1] : 0.0f);
        x_smem[trow * 128 + col_e + 2] = ((valid_0 == 1) ? row_buf[2] : 0.0f);
        x_smem[trow * 128 + col_e + 3] = ((valid_0 == 1) ? row_buf[3] : 0.0f);
        x_smem[trow * 128 + col_e + 4] = ((valid_0 == 1) ? row_buf[4] : 0.0f);
        x_smem[trow * 128 + col_e + 5] = ((valid_0 == 1) ? row_buf[5] : 0.0f);
        x_smem[trow * 128 + col_e + 6] = ((valid_0 == 1) ? row_buf[6] : 0.0f);
        x_smem[trow * 128 + col_e + 7] = ((valid_0 == 1) ? row_buf[7] : 0.0f);
        x_smem[trow * 128 + col_e + 8] = ((valid_0 == 1) ? row_buf[8] : 0.0f);
        x_smem[trow * 128 + col_e + 9] = ((valid_0 == 1) ? row_buf[9] : 0.0f);
        x_smem[trow * 128 + col_e + 10] = ((valid_0 == 1) ? row_buf[10] : 0.0f);
        x_smem[trow * 128 + col_e + 11] = ((valid_0 == 1) ? row_buf[11] : 0.0f);
        x_smem[trow * 128 + col_e + 12] = ((valid_0 == 1) ? row_buf[12] : 0.0f);
        x_smem[trow * 128 + col_e + 13] = ((valid_0 == 1) ? row_buf[13] : 0.0f);
        x_smem[trow * 128 + col_e + 14] = ((valid_0 == 1) ? row_buf[14] : 0.0f);
        x_smem[trow * 128 + col_e + 15] = ((valid_0 == 1) ? row_buf[15] : 0.0f);
        int r_idx_1 = ch * 64 + 32 + trow;
        int valid_1 = ((r_idx_1 < n_s) ? 1 : 0);
        long long lin_1 = ((valid_1 == 1) ? (long long)r_idx_1 * tot_rows / (long long)n_s : 0ll);
        int gh_1 = h_kv * group + (int)(lin_1 % (long long)group);
        int tok_1 = (int)(lin_1 / (long long)group);
        alignas(8) float vload_1[16];
        if (valid_1 == 1) {
            {
                const uint4* _vptr_53 = reinterpret_cast<const uint4*>(Q + (q_batch_base + gh_1 * q_stride_h + tok_1 * q_stride_s) + 0);
                uint4 _vld_53[2];
                #pragma unroll
                for (int _blk = 0; _blk < 2; _blk++) {
                    _vld_53[_blk] = _vptr_53[_blk];
                    uint32_t* _vpairs_53 = reinterpret_cast<uint32_t*>(&_vld_53[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_1[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_53[_pair]) << 16);
                        (&vload_1[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_53[_pair]) & 0xffff0000u);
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
            row_buf[8] = vload_1[8];
            row_buf[9] = vload_1[9];
            row_buf[10] = vload_1[10];
            row_buf[11] = vload_1[11];
            row_buf[12] = vload_1[12];
            row_buf[13] = vload_1[13];
            row_buf[14] = vload_1[14];
            row_buf[15] = vload_1[15];
        } else {
            row_buf[0] = 0.0f;
            row_buf[1] = 0.0f;
            row_buf[2] = 0.0f;
            row_buf[3] = 0.0f;
            row_buf[4] = 0.0f;
            row_buf[5] = 0.0f;
            row_buf[6] = 0.0f;
            row_buf[7] = 0.0f;
            row_buf[8] = 0.0f;
            row_buf[9] = 0.0f;
            row_buf[10] = 0.0f;
            row_buf[11] = 0.0f;
            row_buf[12] = 0.0f;
            row_buf[13] = 0.0f;
            row_buf[14] = 0.0f;
            row_buf[15] = 0.0f;
        }
        row_buf[0] = row_buf[0] * (sgn_hi * 0.088388346f);
        row_buf[1] = row_buf[1] * (sgn_hi * -0.088388346f);
        row_buf[2] = row_buf[2] * (sgn_hi * 0.088388346f);
        row_buf[3] = row_buf[3] * (sgn_hi * 0.088388346f);
        row_buf[4] = row_buf[4] * (sgn_hi * -0.088388346f);
        row_buf[5] = row_buf[5] * (sgn_hi * 0.088388346f);
        row_buf[6] = row_buf[6] * (sgn_hi * -0.088388346f);
        row_buf[7] = row_buf[7] * (sgn_hi * -0.088388346f);
        row_buf[8] = row_buf[8] * (sgn_hi * 0.088388346f);
        row_buf[9] = row_buf[9] * (sgn_hi * 0.088388346f);
        row_buf[10] = row_buf[10] * (sgn_hi * -0.088388346f);
        row_buf[11] = row_buf[11] * (sgn_hi * 0.088388346f);
        row_buf[12] = row_buf[12] * (sgn_hi * -0.088388346f);
        row_buf[13] = row_buf[13] * (sgn_hi * -0.088388346f);
        row_buf[14] = row_buf[14] * (sgn_hi * 0.088388346f);
        row_buf[15] = row_buf[15] * (sgn_hi * -0.088388346f);
        tmp[0] = row_buf[0] + row_buf[1];
        tmp[1] = row_buf[0] - row_buf[1];
        tmp[2] = row_buf[2] + row_buf[3];
        tmp[3] = row_buf[2] - row_buf[3];
        tmp[4] = row_buf[4] + row_buf[5];
        tmp[5] = row_buf[4] - row_buf[5];
        tmp[6] = row_buf[6] + row_buf[7];
        tmp[7] = row_buf[6] - row_buf[7];
        tmp[8] = row_buf[8] + row_buf[9];
        tmp[9] = row_buf[8] - row_buf[9];
        tmp[10] = row_buf[10] + row_buf[11];
        tmp[11] = row_buf[10] - row_buf[11];
        tmp[12] = row_buf[12] + row_buf[13];
        tmp[13] = row_buf[12] - row_buf[13];
        tmp[14] = row_buf[14] + row_buf[15];
        tmp[15] = row_buf[14] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        tmp[0] = row_buf[0] + row_buf[2];
        tmp[1] = row_buf[1] + row_buf[3];
        tmp[2] = row_buf[0] - row_buf[2];
        tmp[3] = row_buf[1] - row_buf[3];
        tmp[4] = row_buf[4] + row_buf[6];
        tmp[5] = row_buf[5] + row_buf[7];
        tmp[6] = row_buf[4] - row_buf[6];
        tmp[7] = row_buf[5] - row_buf[7];
        tmp[8] = row_buf[8] + row_buf[10];
        tmp[9] = row_buf[9] + row_buf[11];
        tmp[10] = row_buf[8] - row_buf[10];
        tmp[11] = row_buf[9] - row_buf[11];
        tmp[12] = row_buf[12] + row_buf[14];
        tmp[13] = row_buf[13] + row_buf[15];
        tmp[14] = row_buf[12] - row_buf[14];
        tmp[15] = row_buf[13] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        tmp[0] = row_buf[0] + row_buf[4];
        tmp[1] = row_buf[1] + row_buf[5];
        tmp[2] = row_buf[2] + row_buf[6];
        tmp[3] = row_buf[3] + row_buf[7];
        tmp[4] = row_buf[0] - row_buf[4];
        tmp[5] = row_buf[1] - row_buf[5];
        tmp[6] = row_buf[2] - row_buf[6];
        tmp[7] = row_buf[3] - row_buf[7];
        tmp[8] = row_buf[8] + row_buf[12];
        tmp[9] = row_buf[9] + row_buf[13];
        tmp[10] = row_buf[10] + row_buf[14];
        tmp[11] = row_buf[11] + row_buf[15];
        tmp[12] = row_buf[8] - row_buf[12];
        tmp[13] = row_buf[9] - row_buf[13];
        tmp[14] = row_buf[10] - row_buf[14];
        tmp[15] = row_buf[11] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        tmp[0] = row_buf[0] + row_buf[8];
        tmp[1] = row_buf[1] + row_buf[9];
        tmp[2] = row_buf[2] + row_buf[10];
        tmp[3] = row_buf[3] + row_buf[11];
        tmp[4] = row_buf[4] + row_buf[12];
        tmp[5] = row_buf[5] + row_buf[13];
        tmp[6] = row_buf[6] + row_buf[14];
        tmp[7] = row_buf[7] + row_buf[15];
        tmp[8] = row_buf[0] - row_buf[8];
        tmp[9] = row_buf[1] - row_buf[9];
        tmp[10] = row_buf[2] - row_buf[10];
        tmp[11] = row_buf[3] - row_buf[11];
        tmp[12] = row_buf[4] - row_buf[12];
        tmp[13] = row_buf[5] - row_buf[13];
        tmp[14] = row_buf[6] - row_buf[14];
        tmp[15] = row_buf[7] - row_buf[15];
        row_buf[0] = tmp[0];
        row_buf[1] = tmp[1];
        row_buf[2] = tmp[2];
        row_buf[3] = tmp[3];
        row_buf[4] = tmp[4];
        row_buf[5] = tmp[5];
        row_buf[6] = tmp[6];
        row_buf[7] = tmp[7];
        row_buf[8] = tmp[8];
        row_buf[9] = tmp[9];
        row_buf[10] = tmp[10];
        row_buf[11] = tmp[11];
        row_buf[12] = tmp[12];
        row_buf[13] = tmp[13];
        row_buf[14] = tmp[14];
        row_buf[15] = tmp[15];
        float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
        tmp[0] = _shfl_xor_sync_54;
        float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
        tmp[1] = _shfl_xor_sync_55;
        float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
        tmp[2] = _shfl_xor_sync_56;
        float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
        tmp[3] = _shfl_xor_sync_57;
        float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
        tmp[4] = _shfl_xor_sync_58;
        float _shfl_xor_sync_59 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
        tmp[5] = _shfl_xor_sync_59;
        float _shfl_xor_sync_60 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
        tmp[6] = _shfl_xor_sync_60;
        float _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
        tmp[7] = _shfl_xor_sync_61;
        float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, row_buf[8], 1);
        tmp[8] = _shfl_xor_sync_62;
        float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, row_buf[9], 1);
        tmp[9] = _shfl_xor_sync_63;
        float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, row_buf[10], 1);
        tmp[10] = _shfl_xor_sync_64;
        float _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, row_buf[11], 1);
        tmp[11] = _shfl_xor_sync_65;
        float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, row_buf[12], 1);
        tmp[12] = _shfl_xor_sync_66;
        float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, row_buf[13], 1);
        tmp[13] = _shfl_xor_sync_67;
        float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, row_buf[14], 1);
        tmp[14] = _shfl_xor_sync_68;
        float _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, row_buf[15], 1);
        tmp[15] = _shfl_xor_sync_69;
        row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        row_buf[8] = (((sub & 1) == 1) ? tmp[8] - row_buf[8] : row_buf[8] + tmp[8]);
        row_buf[9] = (((sub & 1) == 1) ? tmp[9] - row_buf[9] : row_buf[9] + tmp[9]);
        row_buf[10] = (((sub & 1) == 1) ? tmp[10] - row_buf[10] : row_buf[10] + tmp[10]);
        row_buf[11] = (((sub & 1) == 1) ? tmp[11] - row_buf[11] : row_buf[11] + tmp[11]);
        row_buf[12] = (((sub & 1) == 1) ? tmp[12] - row_buf[12] : row_buf[12] + tmp[12]);
        row_buf[13] = (((sub & 1) == 1) ? tmp[13] - row_buf[13] : row_buf[13] + tmp[13]);
        row_buf[14] = (((sub & 1) == 1) ? tmp[14] - row_buf[14] : row_buf[14] + tmp[14]);
        row_buf[15] = (((sub & 1) == 1) ? tmp[15] - row_buf[15] : row_buf[15] + tmp[15]);
        float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
        tmp[0] = _shfl_xor_sync_70;
        float _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
        tmp[1] = _shfl_xor_sync_71;
        float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
        tmp[2] = _shfl_xor_sync_72;
        float _shfl_xor_sync_73 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
        tmp[3] = _shfl_xor_sync_73;
        float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
        tmp[4] = _shfl_xor_sync_74;
        float _shfl_xor_sync_75 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
        tmp[5] = _shfl_xor_sync_75;
        float _shfl_xor_sync_76 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
        tmp[6] = _shfl_xor_sync_76;
        float _shfl_xor_sync_77 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
        tmp[7] = _shfl_xor_sync_77;
        float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, row_buf[8], 2);
        tmp[8] = _shfl_xor_sync_78;
        float _shfl_xor_sync_79 = __shfl_xor_sync(0xFFFFFFFF, row_buf[9], 2);
        tmp[9] = _shfl_xor_sync_79;
        float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, row_buf[10], 2);
        tmp[10] = _shfl_xor_sync_80;
        float _shfl_xor_sync_81 = __shfl_xor_sync(0xFFFFFFFF, row_buf[11], 2);
        tmp[11] = _shfl_xor_sync_81;
        float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, row_buf[12], 2);
        tmp[12] = _shfl_xor_sync_82;
        float _shfl_xor_sync_83 = __shfl_xor_sync(0xFFFFFFFF, row_buf[13], 2);
        tmp[13] = _shfl_xor_sync_83;
        float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, row_buf[14], 2);
        tmp[14] = _shfl_xor_sync_84;
        float _shfl_xor_sync_85 = __shfl_xor_sync(0xFFFFFFFF, row_buf[15], 2);
        tmp[15] = _shfl_xor_sync_85;
        row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        row_buf[8] = (((sub >> 1 & 1) == 1) ? tmp[8] - row_buf[8] : row_buf[8] + tmp[8]);
        row_buf[9] = (((sub >> 1 & 1) == 1) ? tmp[9] - row_buf[9] : row_buf[9] + tmp[9]);
        row_buf[10] = (((sub >> 1 & 1) == 1) ? tmp[10] - row_buf[10] : row_buf[10] + tmp[10]);
        row_buf[11] = (((sub >> 1 & 1) == 1) ? tmp[11] - row_buf[11] : row_buf[11] + tmp[11]);
        row_buf[12] = (((sub >> 1 & 1) == 1) ? tmp[12] - row_buf[12] : row_buf[12] + tmp[12]);
        row_buf[13] = (((sub >> 1 & 1) == 1) ? tmp[13] - row_buf[13] : row_buf[13] + tmp[13]);
        row_buf[14] = (((sub >> 1 & 1) == 1) ? tmp[14] - row_buf[14] : row_buf[14] + tmp[14]);
        row_buf[15] = (((sub >> 1 & 1) == 1) ? tmp[15] - row_buf[15] : row_buf[15] + tmp[15]);
        float _shfl_xor_sync_86 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
        tmp[0] = _shfl_xor_sync_86;
        float _shfl_xor_sync_87 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
        tmp[1] = _shfl_xor_sync_87;
        float _shfl_xor_sync_88 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
        tmp[2] = _shfl_xor_sync_88;
        float _shfl_xor_sync_89 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
        tmp[3] = _shfl_xor_sync_89;
        float _shfl_xor_sync_90 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
        tmp[4] = _shfl_xor_sync_90;
        float _shfl_xor_sync_91 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
        tmp[5] = _shfl_xor_sync_91;
        float _shfl_xor_sync_92 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
        tmp[6] = _shfl_xor_sync_92;
        float _shfl_xor_sync_93 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
        tmp[7] = _shfl_xor_sync_93;
        float _shfl_xor_sync_94 = __shfl_xor_sync(0xFFFFFFFF, row_buf[8], 4);
        tmp[8] = _shfl_xor_sync_94;
        float _shfl_xor_sync_95 = __shfl_xor_sync(0xFFFFFFFF, row_buf[9], 4);
        tmp[9] = _shfl_xor_sync_95;
        float _shfl_xor_sync_96 = __shfl_xor_sync(0xFFFFFFFF, row_buf[10], 4);
        tmp[10] = _shfl_xor_sync_96;
        float _shfl_xor_sync_97 = __shfl_xor_sync(0xFFFFFFFF, row_buf[11], 4);
        tmp[11] = _shfl_xor_sync_97;
        float _shfl_xor_sync_98 = __shfl_xor_sync(0xFFFFFFFF, row_buf[12], 4);
        tmp[12] = _shfl_xor_sync_98;
        float _shfl_xor_sync_99 = __shfl_xor_sync(0xFFFFFFFF, row_buf[13], 4);
        tmp[13] = _shfl_xor_sync_99;
        float _shfl_xor_sync_100 = __shfl_xor_sync(0xFFFFFFFF, row_buf[14], 4);
        tmp[14] = _shfl_xor_sync_100;
        float _shfl_xor_sync_101 = __shfl_xor_sync(0xFFFFFFFF, row_buf[15], 4);
        tmp[15] = _shfl_xor_sync_101;
        row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
        row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
        row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
        row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
        row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
        row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
        row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
        row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
        row_buf[8] = (((sub >> 2 & 1) == 1) ? tmp[8] - row_buf[8] : row_buf[8] + tmp[8]);
        row_buf[9] = (((sub >> 2 & 1) == 1) ? tmp[9] - row_buf[9] : row_buf[9] + tmp[9]);
        row_buf[10] = (((sub >> 2 & 1) == 1) ? tmp[10] - row_buf[10] : row_buf[10] + tmp[10]);
        row_buf[11] = (((sub >> 2 & 1) == 1) ? tmp[11] - row_buf[11] : row_buf[11] + tmp[11]);
        row_buf[12] = (((sub >> 2 & 1) == 1) ? tmp[12] - row_buf[12] : row_buf[12] + tmp[12]);
        row_buf[13] = (((sub >> 2 & 1) == 1) ? tmp[13] - row_buf[13] : row_buf[13] + tmp[13]);
        row_buf[14] = (((sub >> 2 & 1) == 1) ? tmp[14] - row_buf[14] : row_buf[14] + tmp[14]);
        row_buf[15] = (((sub >> 2 & 1) == 1) ? tmp[15] - row_buf[15] : row_buf[15] + tmp[15]);
        x_smem[(32 + trow) * 128 + col_e] = ((valid_1 == 1) ? row_buf[0] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 1] = ((valid_1 == 1) ? row_buf[1] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 2] = ((valid_1 == 1) ? row_buf[2] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 3] = ((valid_1 == 1) ? row_buf[3] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 4] = ((valid_1 == 1) ? row_buf[4] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 5] = ((valid_1 == 1) ? row_buf[5] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 6] = ((valid_1 == 1) ? row_buf[6] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 7] = ((valid_1 == 1) ? row_buf[7] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 8] = ((valid_1 == 1) ? row_buf[8] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 9] = ((valid_1 == 1) ? row_buf[9] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 10] = ((valid_1 == 1) ? row_buf[10] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 11] = ((valid_1 == 1) ? row_buf[11] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 12] = ((valid_1 == 1) ? row_buf[12] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 13] = ((valid_1 == 1) ? row_buf[13] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 14] = ((valid_1 == 1) ? row_buf[14] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 15] = ((valid_1 == 1) ? row_buf[15] : 0.0f);
        __syncthreads();
        #pragma unroll 4
        for (int t = 0; t < 64; t++) {
            int row_off = t * 128;
            a_reg[0] = x_smem[row_off + tr];
            b_reg[0] = x_smem[row_off + tc];
            a_reg[1] = x_smem[row_off + tr + 16];
            b_reg[1] = x_smem[row_off + tc + 16];
            a_reg[2] = x_smem[row_off + tr + 32];
            b_reg[2] = x_smem[row_off + tc + 32];
            a_reg[3] = x_smem[row_off + tr + 48];
            b_reg[3] = x_smem[row_off + tc + 48];
            a_reg[4] = x_smem[row_off + tr + 64];
            b_reg[4] = x_smem[row_off + tc + 64];
            a_reg[5] = x_smem[row_off + tr + 80];
            b_reg[5] = x_smem[row_off + tc + 80];
            a_reg[6] = x_smem[row_off + tr + 96];
            b_reg[6] = x_smem[row_off + tc + 96];
            a_reg[7] = x_smem[row_off + tr + 112];
            b_reg[7] = x_smem[row_off + tc + 112];
            float ai_0 = a_reg[0];
            g_acc[0] = __fmaf_rn(ai_0, b_reg[0], g_acc[0]);
            g_acc[1] = __fmaf_rn(ai_0, b_reg[1], g_acc[1]);
            g_acc[2] = __fmaf_rn(ai_0, b_reg[2], g_acc[2]);
            g_acc[3] = __fmaf_rn(ai_0, b_reg[3], g_acc[3]);
            g_acc[4] = __fmaf_rn(ai_0, b_reg[4], g_acc[4]);
            g_acc[5] = __fmaf_rn(ai_0, b_reg[5], g_acc[5]);
            g_acc[6] = __fmaf_rn(ai_0, b_reg[6], g_acc[6]);
            g_acc[7] = __fmaf_rn(ai_0, b_reg[7], g_acc[7]);
            float ai_1 = a_reg[1];
            g_acc[8] = __fmaf_rn(ai_1, b_reg[0], g_acc[8]);
            g_acc[9] = __fmaf_rn(ai_1, b_reg[1], g_acc[9]);
            g_acc[10] = __fmaf_rn(ai_1, b_reg[2], g_acc[10]);
            g_acc[11] = __fmaf_rn(ai_1, b_reg[3], g_acc[11]);
            g_acc[12] = __fmaf_rn(ai_1, b_reg[4], g_acc[12]);
            g_acc[13] = __fmaf_rn(ai_1, b_reg[5], g_acc[13]);
            g_acc[14] = __fmaf_rn(ai_1, b_reg[6], g_acc[14]);
            g_acc[15] = __fmaf_rn(ai_1, b_reg[7], g_acc[15]);
            float ai_2 = a_reg[2];
            g_acc[16] = __fmaf_rn(ai_2, b_reg[0], g_acc[16]);
            g_acc[17] = __fmaf_rn(ai_2, b_reg[1], g_acc[17]);
            g_acc[18] = __fmaf_rn(ai_2, b_reg[2], g_acc[18]);
            g_acc[19] = __fmaf_rn(ai_2, b_reg[3], g_acc[19]);
            g_acc[20] = __fmaf_rn(ai_2, b_reg[4], g_acc[20]);
            g_acc[21] = __fmaf_rn(ai_2, b_reg[5], g_acc[21]);
            g_acc[22] = __fmaf_rn(ai_2, b_reg[6], g_acc[22]);
            g_acc[23] = __fmaf_rn(ai_2, b_reg[7], g_acc[23]);
            float ai_3 = a_reg[3];
            g_acc[24] = __fmaf_rn(ai_3, b_reg[0], g_acc[24]);
            g_acc[25] = __fmaf_rn(ai_3, b_reg[1], g_acc[25]);
            g_acc[26] = __fmaf_rn(ai_3, b_reg[2], g_acc[26]);
            g_acc[27] = __fmaf_rn(ai_3, b_reg[3], g_acc[27]);
            g_acc[28] = __fmaf_rn(ai_3, b_reg[4], g_acc[28]);
            g_acc[29] = __fmaf_rn(ai_3, b_reg[5], g_acc[29]);
            g_acc[30] = __fmaf_rn(ai_3, b_reg[6], g_acc[30]);
            g_acc[31] = __fmaf_rn(ai_3, b_reg[7], g_acc[31]);
            float ai_4 = a_reg[4];
            g_acc[32] = __fmaf_rn(ai_4, b_reg[0], g_acc[32]);
            g_acc[33] = __fmaf_rn(ai_4, b_reg[1], g_acc[33]);
            g_acc[34] = __fmaf_rn(ai_4, b_reg[2], g_acc[34]);
            g_acc[35] = __fmaf_rn(ai_4, b_reg[3], g_acc[35]);
            g_acc[36] = __fmaf_rn(ai_4, b_reg[4], g_acc[36]);
            g_acc[37] = __fmaf_rn(ai_4, b_reg[5], g_acc[37]);
            g_acc[38] = __fmaf_rn(ai_4, b_reg[6], g_acc[38]);
            g_acc[39] = __fmaf_rn(ai_4, b_reg[7], g_acc[39]);
            float ai_5 = a_reg[5];
            g_acc[40] = __fmaf_rn(ai_5, b_reg[0], g_acc[40]);
            g_acc[41] = __fmaf_rn(ai_5, b_reg[1], g_acc[41]);
            g_acc[42] = __fmaf_rn(ai_5, b_reg[2], g_acc[42]);
            g_acc[43] = __fmaf_rn(ai_5, b_reg[3], g_acc[43]);
            g_acc[44] = __fmaf_rn(ai_5, b_reg[4], g_acc[44]);
            g_acc[45] = __fmaf_rn(ai_5, b_reg[5], g_acc[45]);
            g_acc[46] = __fmaf_rn(ai_5, b_reg[6], g_acc[46]);
            g_acc[47] = __fmaf_rn(ai_5, b_reg[7], g_acc[47]);
            float ai_6 = a_reg[6];
            g_acc[48] = __fmaf_rn(ai_6, b_reg[0], g_acc[48]);
            g_acc[49] = __fmaf_rn(ai_6, b_reg[1], g_acc[49]);
            g_acc[50] = __fmaf_rn(ai_6, b_reg[2], g_acc[50]);
            g_acc[51] = __fmaf_rn(ai_6, b_reg[3], g_acc[51]);
            g_acc[52] = __fmaf_rn(ai_6, b_reg[4], g_acc[52]);
            g_acc[53] = __fmaf_rn(ai_6, b_reg[5], g_acc[53]);
            g_acc[54] = __fmaf_rn(ai_6, b_reg[6], g_acc[54]);
            g_acc[55] = __fmaf_rn(ai_6, b_reg[7], g_acc[55]);
            float ai_7 = a_reg[7];
            g_acc[56] = __fmaf_rn(ai_7, b_reg[0], g_acc[56]);
            g_acc[57] = __fmaf_rn(ai_7, b_reg[1], g_acc[57]);
            g_acc[58] = __fmaf_rn(ai_7, b_reg[2], g_acc[58]);
            g_acc[59] = __fmaf_rn(ai_7, b_reg[3], g_acc[59]);
            g_acc[60] = __fmaf_rn(ai_7, b_reg[4], g_acc[60]);
            g_acc[61] = __fmaf_rn(ai_7, b_reg[5], g_acc[61]);
            g_acc[62] = __fmaf_rn(ai_7, b_reg[6], g_acc[62]);
            g_acc[63] = __fmaf_rn(ai_7, b_reg[7], g_acc[63]);
        }
        __syncthreads();
    }
    if (tr == tc) {
        float dsum = 0.0f;
        dsum = dsum + g_acc[0];
        dsum = dsum + g_acc[9];
        dsum = dsum + g_acc[18];
        dsum = dsum + g_acc[27];
        dsum = dsum + g_acc[36];
        dsum = dsum + g_acc[45];
        dsum = dsum + g_acc[54];
        dsum = dsum + g_acc[63];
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
    int gr_0 = tr * 128;
    int gc_0 = gr_0 + tc;
    g_smem[gc_0] = g_acc[0] * inv_tr;
    int gc_1 = gr_0 + tc + 16;
    g_smem[gc_1] = g_acc[1] * inv_tr;
    int gc_2 = gr_0 + tc + 32;
    g_smem[gc_2] = g_acc[2] * inv_tr;
    int gc_3 = gr_0 + tc + 48;
    g_smem[gc_3] = g_acc[3] * inv_tr;
    int gc_4 = gr_0 + tc + 64;
    g_smem[gc_4] = g_acc[4] * inv_tr;
    int gc_5 = gr_0 + tc + 80;
    g_smem[gc_5] = g_acc[5] * inv_tr;
    int gc_6 = gr_0 + tc + 96;
    g_smem[gc_6] = g_acc[6] * inv_tr;
    int gc_7 = gr_0 + tc + 112;
    g_smem[gc_7] = g_acc[7] * inv_tr;
    int gr_1 = (tr + 16) * 128;
    int gc_8 = gr_1 + tc;
    g_smem[gc_8] = g_acc[8] * inv_tr;
    int gc_9 = gr_1 + tc + 16;
    g_smem[gc_9] = g_acc[9] * inv_tr;
    int gc_10 = gr_1 + tc + 32;
    g_smem[gc_10] = g_acc[10] * inv_tr;
    int gc_11 = gr_1 + tc + 48;
    g_smem[gc_11] = g_acc[11] * inv_tr;
    int gc_12 = gr_1 + tc + 64;
    g_smem[gc_12] = g_acc[12] * inv_tr;
    int gc_13 = gr_1 + tc + 80;
    g_smem[gc_13] = g_acc[13] * inv_tr;
    int gc_14 = gr_1 + tc + 96;
    g_smem[gc_14] = g_acc[14] * inv_tr;
    int gc_15 = gr_1 + tc + 112;
    g_smem[gc_15] = g_acc[15] * inv_tr;
    int gr_2 = (tr + 32) * 128;
    int gc_16 = gr_2 + tc;
    g_smem[gc_16] = g_acc[16] * inv_tr;
    int gc_17 = gr_2 + tc + 16;
    g_smem[gc_17] = g_acc[17] * inv_tr;
    int gc_18 = gr_2 + tc + 32;
    g_smem[gc_18] = g_acc[18] * inv_tr;
    int gc_19 = gr_2 + tc + 48;
    g_smem[gc_19] = g_acc[19] * inv_tr;
    int gc_20 = gr_2 + tc + 64;
    g_smem[gc_20] = g_acc[20] * inv_tr;
    int gc_21 = gr_2 + tc + 80;
    g_smem[gc_21] = g_acc[21] * inv_tr;
    int gc_22 = gr_2 + tc + 96;
    g_smem[gc_22] = g_acc[22] * inv_tr;
    int gc_23 = gr_2 + tc + 112;
    g_smem[gc_23] = g_acc[23] * inv_tr;
    int gr_3 = (tr + 48) * 128;
    int gc_24 = gr_3 + tc;
    g_smem[gc_24] = g_acc[24] * inv_tr;
    int gc_25 = gr_3 + tc + 16;
    g_smem[gc_25] = g_acc[25] * inv_tr;
    int gc_26 = gr_3 + tc + 32;
    g_smem[gc_26] = g_acc[26] * inv_tr;
    int gc_27 = gr_3 + tc + 48;
    g_smem[gc_27] = g_acc[27] * inv_tr;
    int gc_28 = gr_3 + tc + 64;
    g_smem[gc_28] = g_acc[28] * inv_tr;
    int gc_29 = gr_3 + tc + 80;
    g_smem[gc_29] = g_acc[29] * inv_tr;
    int gc_30 = gr_3 + tc + 96;
    g_smem[gc_30] = g_acc[30] * inv_tr;
    int gc_31 = gr_3 + tc + 112;
    g_smem[gc_31] = g_acc[31] * inv_tr;
    int gr_4 = (tr + 64) * 128;
    int gc_32 = gr_4 + tc;
    g_smem[gc_32] = g_acc[32] * inv_tr;
    int gc_33 = gr_4 + tc + 16;
    g_smem[gc_33] = g_acc[33] * inv_tr;
    int gc_34 = gr_4 + tc + 32;
    g_smem[gc_34] = g_acc[34] * inv_tr;
    int gc_35 = gr_4 + tc + 48;
    g_smem[gc_35] = g_acc[35] * inv_tr;
    int gc_36 = gr_4 + tc + 64;
    g_smem[gc_36] = g_acc[36] * inv_tr;
    int gc_37 = gr_4 + tc + 80;
    g_smem[gc_37] = g_acc[37] * inv_tr;
    int gc_38 = gr_4 + tc + 96;
    g_smem[gc_38] = g_acc[38] * inv_tr;
    int gc_39 = gr_4 + tc + 112;
    g_smem[gc_39] = g_acc[39] * inv_tr;
    int gr_5 = (tr + 80) * 128;
    int gc_40 = gr_5 + tc;
    g_smem[gc_40] = g_acc[40] * inv_tr;
    int gc_41 = gr_5 + tc + 16;
    g_smem[gc_41] = g_acc[41] * inv_tr;
    int gc_42 = gr_5 + tc + 32;
    g_smem[gc_42] = g_acc[42] * inv_tr;
    int gc_43 = gr_5 + tc + 48;
    g_smem[gc_43] = g_acc[43] * inv_tr;
    int gc_44 = gr_5 + tc + 64;
    g_smem[gc_44] = g_acc[44] * inv_tr;
    int gc_45 = gr_5 + tc + 80;
    g_smem[gc_45] = g_acc[45] * inv_tr;
    int gc_46 = gr_5 + tc + 96;
    g_smem[gc_46] = g_acc[46] * inv_tr;
    int gc_47 = gr_5 + tc + 112;
    g_smem[gc_47] = g_acc[47] * inv_tr;
    int gr_6 = (tr + 96) * 128;
    int gc_48 = gr_6 + tc;
    g_smem[gc_48] = g_acc[48] * inv_tr;
    int gc_49 = gr_6 + tc + 16;
    g_smem[gc_49] = g_acc[49] * inv_tr;
    int gc_50 = gr_6 + tc + 32;
    g_smem[gc_50] = g_acc[50] * inv_tr;
    int gc_51 = gr_6 + tc + 48;
    g_smem[gc_51] = g_acc[51] * inv_tr;
    int gc_52 = gr_6 + tc + 64;
    g_smem[gc_52] = g_acc[52] * inv_tr;
    int gc_53 = gr_6 + tc + 80;
    g_smem[gc_53] = g_acc[53] * inv_tr;
    int gc_54 = gr_6 + tc + 96;
    g_smem[gc_54] = g_acc[54] * inv_tr;
    int gc_55 = gr_6 + tc + 112;
    g_smem[gc_55] = g_acc[55] * inv_tr;
    int gr_7 = (tr + 112) * 128;
    int gc_56 = gr_7 + tc;
    g_smem[gc_56] = g_acc[56] * inv_tr;
    int gc_57 = gr_7 + tc + 16;
    g_smem[gc_57] = g_acc[57] * inv_tr;
    int gc_58 = gr_7 + tc + 32;
    g_smem[gc_58] = g_acc[58] * inv_tr;
    int gc_59 = gr_7 + tc + 48;
    g_smem[gc_59] = g_acc[59] * inv_tr;
    int gc_60 = gr_7 + tc + 64;
    g_smem[gc_60] = g_acc[60] * inv_tr;
    int gc_61 = gr_7 + tc + 80;
    g_smem[gc_61] = g_acc[61] * inv_tr;
    int gc_62 = gr_7 + tc + 96;
    g_smem[gc_62] = g_acc[62] * inv_tr;
    int gc_63 = gr_7 + tc + 112;
    g_smem[gc_63] = g_acc[63] * inv_tr;
    __syncthreads();
    long long tot_rows_0 = (long long)s_kv * 1ll;
    int n_s_0 = ((tot_rows_0 < 64ll) ? (int)tot_rows_0 : 64);
    alignas(8) float g_acc_0[64];
    alignas(8) float tmp_0[16];
    alignas(8) float row_buf_0[16];
    alignas(8) float a_reg_0[8];
    alignas(8) float b_reg_0[8];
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
    g_acc_0[16] = 0.0f;
    g_acc_0[17] = 0.0f;
    g_acc_0[18] = 0.0f;
    g_acc_0[19] = 0.0f;
    g_acc_0[20] = 0.0f;
    g_acc_0[21] = 0.0f;
    g_acc_0[22] = 0.0f;
    g_acc_0[23] = 0.0f;
    g_acc_0[24] = 0.0f;
    g_acc_0[25] = 0.0f;
    g_acc_0[26] = 0.0f;
    g_acc_0[27] = 0.0f;
    g_acc_0[28] = 0.0f;
    g_acc_0[29] = 0.0f;
    g_acc_0[30] = 0.0f;
    g_acc_0[31] = 0.0f;
    g_acc_0[32] = 0.0f;
    g_acc_0[33] = 0.0f;
    g_acc_0[34] = 0.0f;
    g_acc_0[35] = 0.0f;
    g_acc_0[36] = 0.0f;
    g_acc_0[37] = 0.0f;
    g_acc_0[38] = 0.0f;
    g_acc_0[39] = 0.0f;
    g_acc_0[40] = 0.0f;
    g_acc_0[41] = 0.0f;
    g_acc_0[42] = 0.0f;
    g_acc_0[43] = 0.0f;
    g_acc_0[44] = 0.0f;
    g_acc_0[45] = 0.0f;
    g_acc_0[46] = 0.0f;
    g_acc_0[47] = 0.0f;
    g_acc_0[48] = 0.0f;
    g_acc_0[49] = 0.0f;
    g_acc_0[50] = 0.0f;
    g_acc_0[51] = 0.0f;
    g_acc_0[52] = 0.0f;
    g_acc_0[53] = 0.0f;
    g_acc_0[54] = 0.0f;
    g_acc_0[55] = 0.0f;
    g_acc_0[56] = 0.0f;
    g_acc_0[57] = 0.0f;
    g_acc_0[58] = 0.0f;
    g_acc_0[59] = 0.0f;
    g_acc_0[60] = 0.0f;
    g_acc_0[61] = 0.0f;
    g_acc_0[62] = 0.0f;
    g_acc_0[63] = 0.0f;
    for (int ch_1 = 0; ch_1 < 1; ch_1++) {
        int r_idx_2 = ch_1 * 64 + trow;
        int valid_2 = ((r_idx_2 < n_s_0) ? 1 : 0);
        long long lin_2 = ((valid_2 == 1) ? (long long)r_idx_2 * tot_rows_0 / (long long)n_s_0 : 0ll);
        int gh_2 = h_kv + (int)(lin_2 % 1ll);
        int tok_2 = (int)(lin_2 / 1ll);
        alignas(8) float vload_2[16];
        if (valid_2 == 1) {
            {
                const uint4* _vptr_102 = reinterpret_cast<const uint4*>(K + (k_batch_base + gh_2 * k_stride_h + tok_2 * k_stride_s) + 0);
                uint4 _vld_102[2];
                #pragma unroll
                for (int _blk = 0; _blk < 2; _blk++) {
                    _vld_102[_blk] = _vptr_102[_blk];
                    uint32_t* _vpairs_102 = reinterpret_cast<uint32_t*>(&_vld_102[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_2[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_102[_pair]) << 16);
                        (&vload_2[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_102[_pair]) & 0xffff0000u);
                    }
                }
            }
            float _sub_103;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_103) : "f"(vload_2[0]), "f"(mk[0]));
            row_buf_0[0] = _sub_103;
            float _sub_104;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_104) : "f"(vload_2[1]), "f"(mk[1]));
            row_buf_0[1] = _sub_104;
            float _sub_105;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_105) : "f"(vload_2[2]), "f"(mk[2]));
            row_buf_0[2] = _sub_105;
            float _sub_106;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_106) : "f"(vload_2[3]), "f"(mk[3]));
            row_buf_0[3] = _sub_106;
            float _sub_107;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_107) : "f"(vload_2[4]), "f"(mk[4]));
            row_buf_0[4] = _sub_107;
            float _sub_108;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_108) : "f"(vload_2[5]), "f"(mk[5]));
            row_buf_0[5] = _sub_108;
            float _sub_109;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_109) : "f"(vload_2[6]), "f"(mk[6]));
            row_buf_0[6] = _sub_109;
            float _sub_110;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_110) : "f"(vload_2[7]), "f"(mk[7]));
            row_buf_0[7] = _sub_110;
            float _sub_111;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_111) : "f"(vload_2[8]), "f"(mk[8]));
            row_buf_0[8] = _sub_111;
            float _sub_112;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_112) : "f"(vload_2[9]), "f"(mk[9]));
            row_buf_0[9] = _sub_112;
            float _sub_113;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_113) : "f"(vload_2[10]), "f"(mk[10]));
            row_buf_0[10] = _sub_113;
            float _sub_114;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_114) : "f"(vload_2[11]), "f"(mk[11]));
            row_buf_0[11] = _sub_114;
            float _sub_115;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_115) : "f"(vload_2[12]), "f"(mk[12]));
            row_buf_0[12] = _sub_115;
            float _sub_116;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_116) : "f"(vload_2[13]), "f"(mk[13]));
            row_buf_0[13] = _sub_116;
            float _sub_117;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_117) : "f"(vload_2[14]), "f"(mk[14]));
            row_buf_0[14] = _sub_117;
            float _sub_118;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_118) : "f"(vload_2[15]), "f"(mk[15]));
            row_buf_0[15] = _sub_118;
        } else {
            row_buf_0[0] = 0.0f;
            row_buf_0[1] = 0.0f;
            row_buf_0[2] = 0.0f;
            row_buf_0[3] = 0.0f;
            row_buf_0[4] = 0.0f;
            row_buf_0[5] = 0.0f;
            row_buf_0[6] = 0.0f;
            row_buf_0[7] = 0.0f;
            row_buf_0[8] = 0.0f;
            row_buf_0[9] = 0.0f;
            row_buf_0[10] = 0.0f;
            row_buf_0[11] = 0.0f;
            row_buf_0[12] = 0.0f;
            row_buf_0[13] = 0.0f;
            row_buf_0[14] = 0.0f;
            row_buf_0[15] = 0.0f;
        }
        row_buf_0[0] = row_buf_0[0] * (sgn_hi * 0.088388346f);
        row_buf_0[1] = row_buf_0[1] * (sgn_hi * -0.088388346f);
        row_buf_0[2] = row_buf_0[2] * (sgn_hi * 0.088388346f);
        row_buf_0[3] = row_buf_0[3] * (sgn_hi * 0.088388346f);
        row_buf_0[4] = row_buf_0[4] * (sgn_hi * -0.088388346f);
        row_buf_0[5] = row_buf_0[5] * (sgn_hi * 0.088388346f);
        row_buf_0[6] = row_buf_0[6] * (sgn_hi * -0.088388346f);
        row_buf_0[7] = row_buf_0[7] * (sgn_hi * -0.088388346f);
        row_buf_0[8] = row_buf_0[8] * (sgn_hi * 0.088388346f);
        row_buf_0[9] = row_buf_0[9] * (sgn_hi * 0.088388346f);
        row_buf_0[10] = row_buf_0[10] * (sgn_hi * -0.088388346f);
        row_buf_0[11] = row_buf_0[11] * (sgn_hi * 0.088388346f);
        row_buf_0[12] = row_buf_0[12] * (sgn_hi * -0.088388346f);
        row_buf_0[13] = row_buf_0[13] * (sgn_hi * -0.088388346f);
        row_buf_0[14] = row_buf_0[14] * (sgn_hi * 0.088388346f);
        row_buf_0[15] = row_buf_0[15] * (sgn_hi * -0.088388346f);
        tmp_0[0] = row_buf_0[0] + row_buf_0[1];
        tmp_0[1] = row_buf_0[0] - row_buf_0[1];
        tmp_0[2] = row_buf_0[2] + row_buf_0[3];
        tmp_0[3] = row_buf_0[2] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[5];
        tmp_0[5] = row_buf_0[4] - row_buf_0[5];
        tmp_0[6] = row_buf_0[6] + row_buf_0[7];
        tmp_0[7] = row_buf_0[6] - row_buf_0[7];
        tmp_0[8] = row_buf_0[8] + row_buf_0[9];
        tmp_0[9] = row_buf_0[8] - row_buf_0[9];
        tmp_0[10] = row_buf_0[10] + row_buf_0[11];
        tmp_0[11] = row_buf_0[10] - row_buf_0[11];
        tmp_0[12] = row_buf_0[12] + row_buf_0[13];
        tmp_0[13] = row_buf_0[12] - row_buf_0[13];
        tmp_0[14] = row_buf_0[14] + row_buf_0[15];
        tmp_0[15] = row_buf_0[14] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        tmp_0[0] = row_buf_0[0] + row_buf_0[2];
        tmp_0[1] = row_buf_0[1] + row_buf_0[3];
        tmp_0[2] = row_buf_0[0] - row_buf_0[2];
        tmp_0[3] = row_buf_0[1] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[6];
        tmp_0[5] = row_buf_0[5] + row_buf_0[7];
        tmp_0[6] = row_buf_0[4] - row_buf_0[6];
        tmp_0[7] = row_buf_0[5] - row_buf_0[7];
        tmp_0[8] = row_buf_0[8] + row_buf_0[10];
        tmp_0[9] = row_buf_0[9] + row_buf_0[11];
        tmp_0[10] = row_buf_0[8] - row_buf_0[10];
        tmp_0[11] = row_buf_0[9] - row_buf_0[11];
        tmp_0[12] = row_buf_0[12] + row_buf_0[14];
        tmp_0[13] = row_buf_0[13] + row_buf_0[15];
        tmp_0[14] = row_buf_0[12] - row_buf_0[14];
        tmp_0[15] = row_buf_0[13] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        tmp_0[0] = row_buf_0[0] + row_buf_0[4];
        tmp_0[1] = row_buf_0[1] + row_buf_0[5];
        tmp_0[2] = row_buf_0[2] + row_buf_0[6];
        tmp_0[3] = row_buf_0[3] + row_buf_0[7];
        tmp_0[4] = row_buf_0[0] - row_buf_0[4];
        tmp_0[5] = row_buf_0[1] - row_buf_0[5];
        tmp_0[6] = row_buf_0[2] - row_buf_0[6];
        tmp_0[7] = row_buf_0[3] - row_buf_0[7];
        tmp_0[8] = row_buf_0[8] + row_buf_0[12];
        tmp_0[9] = row_buf_0[9] + row_buf_0[13];
        tmp_0[10] = row_buf_0[10] + row_buf_0[14];
        tmp_0[11] = row_buf_0[11] + row_buf_0[15];
        tmp_0[12] = row_buf_0[8] - row_buf_0[12];
        tmp_0[13] = row_buf_0[9] - row_buf_0[13];
        tmp_0[14] = row_buf_0[10] - row_buf_0[14];
        tmp_0[15] = row_buf_0[11] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        tmp_0[0] = row_buf_0[0] + row_buf_0[8];
        tmp_0[1] = row_buf_0[1] + row_buf_0[9];
        tmp_0[2] = row_buf_0[2] + row_buf_0[10];
        tmp_0[3] = row_buf_0[3] + row_buf_0[11];
        tmp_0[4] = row_buf_0[4] + row_buf_0[12];
        tmp_0[5] = row_buf_0[5] + row_buf_0[13];
        tmp_0[6] = row_buf_0[6] + row_buf_0[14];
        tmp_0[7] = row_buf_0[7] + row_buf_0[15];
        tmp_0[8] = row_buf_0[0] - row_buf_0[8];
        tmp_0[9] = row_buf_0[1] - row_buf_0[9];
        tmp_0[10] = row_buf_0[2] - row_buf_0[10];
        tmp_0[11] = row_buf_0[3] - row_buf_0[11];
        tmp_0[12] = row_buf_0[4] - row_buf_0[12];
        tmp_0[13] = row_buf_0[5] - row_buf_0[13];
        tmp_0[14] = row_buf_0[6] - row_buf_0[14];
        tmp_0[15] = row_buf_0[7] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        float _shfl_xor_sync_119 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 1);
        tmp_0[0] = _shfl_xor_sync_119;
        float _shfl_xor_sync_120 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 1);
        tmp_0[1] = _shfl_xor_sync_120;
        float _shfl_xor_sync_121 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 1);
        tmp_0[2] = _shfl_xor_sync_121;
        float _shfl_xor_sync_122 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 1);
        tmp_0[3] = _shfl_xor_sync_122;
        float _shfl_xor_sync_123 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 1);
        tmp_0[4] = _shfl_xor_sync_123;
        float _shfl_xor_sync_124 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 1);
        tmp_0[5] = _shfl_xor_sync_124;
        float _shfl_xor_sync_125 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 1);
        tmp_0[6] = _shfl_xor_sync_125;
        float _shfl_xor_sync_126 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 1);
        tmp_0[7] = _shfl_xor_sync_126;
        float _shfl_xor_sync_127 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[8], 1);
        tmp_0[8] = _shfl_xor_sync_127;
        float _shfl_xor_sync_128 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[9], 1);
        tmp_0[9] = _shfl_xor_sync_128;
        float _shfl_xor_sync_129 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[10], 1);
        tmp_0[10] = _shfl_xor_sync_129;
        float _shfl_xor_sync_130 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[11], 1);
        tmp_0[11] = _shfl_xor_sync_130;
        float _shfl_xor_sync_131 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[12], 1);
        tmp_0[12] = _shfl_xor_sync_131;
        float _shfl_xor_sync_132 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[13], 1);
        tmp_0[13] = _shfl_xor_sync_132;
        float _shfl_xor_sync_133 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[14], 1);
        tmp_0[14] = _shfl_xor_sync_133;
        float _shfl_xor_sync_134 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[15], 1);
        tmp_0[15] = _shfl_xor_sync_134;
        row_buf_0[0] = (((sub & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        row_buf_0[8] = (((sub & 1) == 1) ? tmp_0[8] - row_buf_0[8] : row_buf_0[8] + tmp_0[8]);
        row_buf_0[9] = (((sub & 1) == 1) ? tmp_0[9] - row_buf_0[9] : row_buf_0[9] + tmp_0[9]);
        row_buf_0[10] = (((sub & 1) == 1) ? tmp_0[10] - row_buf_0[10] : row_buf_0[10] + tmp_0[10]);
        row_buf_0[11] = (((sub & 1) == 1) ? tmp_0[11] - row_buf_0[11] : row_buf_0[11] + tmp_0[11]);
        row_buf_0[12] = (((sub & 1) == 1) ? tmp_0[12] - row_buf_0[12] : row_buf_0[12] + tmp_0[12]);
        row_buf_0[13] = (((sub & 1) == 1) ? tmp_0[13] - row_buf_0[13] : row_buf_0[13] + tmp_0[13]);
        row_buf_0[14] = (((sub & 1) == 1) ? tmp_0[14] - row_buf_0[14] : row_buf_0[14] + tmp_0[14]);
        row_buf_0[15] = (((sub & 1) == 1) ? tmp_0[15] - row_buf_0[15] : row_buf_0[15] + tmp_0[15]);
        float _shfl_xor_sync_135 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 2);
        tmp_0[0] = _shfl_xor_sync_135;
        float _shfl_xor_sync_136 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 2);
        tmp_0[1] = _shfl_xor_sync_136;
        float _shfl_xor_sync_137 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 2);
        tmp_0[2] = _shfl_xor_sync_137;
        float _shfl_xor_sync_138 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 2);
        tmp_0[3] = _shfl_xor_sync_138;
        float _shfl_xor_sync_139 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 2);
        tmp_0[4] = _shfl_xor_sync_139;
        float _shfl_xor_sync_140 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 2);
        tmp_0[5] = _shfl_xor_sync_140;
        float _shfl_xor_sync_141 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 2);
        tmp_0[6] = _shfl_xor_sync_141;
        float _shfl_xor_sync_142 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 2);
        tmp_0[7] = _shfl_xor_sync_142;
        float _shfl_xor_sync_143 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[8], 2);
        tmp_0[8] = _shfl_xor_sync_143;
        float _shfl_xor_sync_144 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[9], 2);
        tmp_0[9] = _shfl_xor_sync_144;
        float _shfl_xor_sync_145 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[10], 2);
        tmp_0[10] = _shfl_xor_sync_145;
        float _shfl_xor_sync_146 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[11], 2);
        tmp_0[11] = _shfl_xor_sync_146;
        float _shfl_xor_sync_147 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[12], 2);
        tmp_0[12] = _shfl_xor_sync_147;
        float _shfl_xor_sync_148 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[13], 2);
        tmp_0[13] = _shfl_xor_sync_148;
        float _shfl_xor_sync_149 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[14], 2);
        tmp_0[14] = _shfl_xor_sync_149;
        float _shfl_xor_sync_150 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[15], 2);
        tmp_0[15] = _shfl_xor_sync_150;
        row_buf_0[0] = (((sub >> 1 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 1 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 1 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 1 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 1 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 1 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 1 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 1 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        row_buf_0[8] = (((sub >> 1 & 1) == 1) ? tmp_0[8] - row_buf_0[8] : row_buf_0[8] + tmp_0[8]);
        row_buf_0[9] = (((sub >> 1 & 1) == 1) ? tmp_0[9] - row_buf_0[9] : row_buf_0[9] + tmp_0[9]);
        row_buf_0[10] = (((sub >> 1 & 1) == 1) ? tmp_0[10] - row_buf_0[10] : row_buf_0[10] + tmp_0[10]);
        row_buf_0[11] = (((sub >> 1 & 1) == 1) ? tmp_0[11] - row_buf_0[11] : row_buf_0[11] + tmp_0[11]);
        row_buf_0[12] = (((sub >> 1 & 1) == 1) ? tmp_0[12] - row_buf_0[12] : row_buf_0[12] + tmp_0[12]);
        row_buf_0[13] = (((sub >> 1 & 1) == 1) ? tmp_0[13] - row_buf_0[13] : row_buf_0[13] + tmp_0[13]);
        row_buf_0[14] = (((sub >> 1 & 1) == 1) ? tmp_0[14] - row_buf_0[14] : row_buf_0[14] + tmp_0[14]);
        row_buf_0[15] = (((sub >> 1 & 1) == 1) ? tmp_0[15] - row_buf_0[15] : row_buf_0[15] + tmp_0[15]);
        float _shfl_xor_sync_151 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 4);
        tmp_0[0] = _shfl_xor_sync_151;
        float _shfl_xor_sync_152 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 4);
        tmp_0[1] = _shfl_xor_sync_152;
        float _shfl_xor_sync_153 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 4);
        tmp_0[2] = _shfl_xor_sync_153;
        float _shfl_xor_sync_154 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 4);
        tmp_0[3] = _shfl_xor_sync_154;
        float _shfl_xor_sync_155 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 4);
        tmp_0[4] = _shfl_xor_sync_155;
        float _shfl_xor_sync_156 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 4);
        tmp_0[5] = _shfl_xor_sync_156;
        float _shfl_xor_sync_157 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 4);
        tmp_0[6] = _shfl_xor_sync_157;
        float _shfl_xor_sync_158 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 4);
        tmp_0[7] = _shfl_xor_sync_158;
        float _shfl_xor_sync_159 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[8], 4);
        tmp_0[8] = _shfl_xor_sync_159;
        float _shfl_xor_sync_160 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[9], 4);
        tmp_0[9] = _shfl_xor_sync_160;
        float _shfl_xor_sync_161 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[10], 4);
        tmp_0[10] = _shfl_xor_sync_161;
        float _shfl_xor_sync_162 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[11], 4);
        tmp_0[11] = _shfl_xor_sync_162;
        float _shfl_xor_sync_163 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[12], 4);
        tmp_0[12] = _shfl_xor_sync_163;
        float _shfl_xor_sync_164 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[13], 4);
        tmp_0[13] = _shfl_xor_sync_164;
        float _shfl_xor_sync_165 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[14], 4);
        tmp_0[14] = _shfl_xor_sync_165;
        float _shfl_xor_sync_166 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[15], 4);
        tmp_0[15] = _shfl_xor_sync_166;
        row_buf_0[0] = (((sub >> 2 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 2 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 2 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 2 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 2 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 2 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 2 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 2 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        row_buf_0[8] = (((sub >> 2 & 1) == 1) ? tmp_0[8] - row_buf_0[8] : row_buf_0[8] + tmp_0[8]);
        row_buf_0[9] = (((sub >> 2 & 1) == 1) ? tmp_0[9] - row_buf_0[9] : row_buf_0[9] + tmp_0[9]);
        row_buf_0[10] = (((sub >> 2 & 1) == 1) ? tmp_0[10] - row_buf_0[10] : row_buf_0[10] + tmp_0[10]);
        row_buf_0[11] = (((sub >> 2 & 1) == 1) ? tmp_0[11] - row_buf_0[11] : row_buf_0[11] + tmp_0[11]);
        row_buf_0[12] = (((sub >> 2 & 1) == 1) ? tmp_0[12] - row_buf_0[12] : row_buf_0[12] + tmp_0[12]);
        row_buf_0[13] = (((sub >> 2 & 1) == 1) ? tmp_0[13] - row_buf_0[13] : row_buf_0[13] + tmp_0[13]);
        row_buf_0[14] = (((sub >> 2 & 1) == 1) ? tmp_0[14] - row_buf_0[14] : row_buf_0[14] + tmp_0[14]);
        row_buf_0[15] = (((sub >> 2 & 1) == 1) ? tmp_0[15] - row_buf_0[15] : row_buf_0[15] + tmp_0[15]);
        x_smem[trow * 128 + col_e] = ((valid_2 == 1) ? row_buf_0[0] : 0.0f);
        x_smem[trow * 128 + col_e + 1] = ((valid_2 == 1) ? row_buf_0[1] : 0.0f);
        x_smem[trow * 128 + col_e + 2] = ((valid_2 == 1) ? row_buf_0[2] : 0.0f);
        x_smem[trow * 128 + col_e + 3] = ((valid_2 == 1) ? row_buf_0[3] : 0.0f);
        x_smem[trow * 128 + col_e + 4] = ((valid_2 == 1) ? row_buf_0[4] : 0.0f);
        x_smem[trow * 128 + col_e + 5] = ((valid_2 == 1) ? row_buf_0[5] : 0.0f);
        x_smem[trow * 128 + col_e + 6] = ((valid_2 == 1) ? row_buf_0[6] : 0.0f);
        x_smem[trow * 128 + col_e + 7] = ((valid_2 == 1) ? row_buf_0[7] : 0.0f);
        x_smem[trow * 128 + col_e + 8] = ((valid_2 == 1) ? row_buf_0[8] : 0.0f);
        x_smem[trow * 128 + col_e + 9] = ((valid_2 == 1) ? row_buf_0[9] : 0.0f);
        x_smem[trow * 128 + col_e + 10] = ((valid_2 == 1) ? row_buf_0[10] : 0.0f);
        x_smem[trow * 128 + col_e + 11] = ((valid_2 == 1) ? row_buf_0[11] : 0.0f);
        x_smem[trow * 128 + col_e + 12] = ((valid_2 == 1) ? row_buf_0[12] : 0.0f);
        x_smem[trow * 128 + col_e + 13] = ((valid_2 == 1) ? row_buf_0[13] : 0.0f);
        x_smem[trow * 128 + col_e + 14] = ((valid_2 == 1) ? row_buf_0[14] : 0.0f);
        x_smem[trow * 128 + col_e + 15] = ((valid_2 == 1) ? row_buf_0[15] : 0.0f);
        int r_idx_3 = ch_1 * 64 + 32 + trow;
        int valid_3 = ((r_idx_3 < n_s_0) ? 1 : 0);
        long long lin_3 = ((valid_3 == 1) ? (long long)r_idx_3 * tot_rows_0 / (long long)n_s_0 : 0ll);
        int gh_3 = h_kv + (int)(lin_3 % 1ll);
        int tok_3 = (int)(lin_3 / 1ll);
        alignas(8) float vload_3[16];
        if (valid_3 == 1) {
            {
                const uint4* _vptr_167 = reinterpret_cast<const uint4*>(K + (k_batch_base + gh_3 * k_stride_h + tok_3 * k_stride_s) + 0);
                uint4 _vld_167[2];
                #pragma unroll
                for (int _blk = 0; _blk < 2; _blk++) {
                    _vld_167[_blk] = _vptr_167[_blk];
                    uint32_t* _vpairs_167 = reinterpret_cast<uint32_t*>(&_vld_167[_blk]);
                    #pragma unroll
                    for (int _pair = 0; _pair < 4; _pair++) {
                        (&vload_3[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_167[_pair]) << 16);
                        (&vload_3[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_167[_pair]) & 0xffff0000u);
                    }
                }
            }
            float _sub_168;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_168) : "f"(vload_3[0]), "f"(mk[0]));
            row_buf_0[0] = _sub_168;
            float _sub_169;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_169) : "f"(vload_3[1]), "f"(mk[1]));
            row_buf_0[1] = _sub_169;
            float _sub_170;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_170) : "f"(vload_3[2]), "f"(mk[2]));
            row_buf_0[2] = _sub_170;
            float _sub_171;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_171) : "f"(vload_3[3]), "f"(mk[3]));
            row_buf_0[3] = _sub_171;
            float _sub_172;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_172) : "f"(vload_3[4]), "f"(mk[4]));
            row_buf_0[4] = _sub_172;
            float _sub_173;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_173) : "f"(vload_3[5]), "f"(mk[5]));
            row_buf_0[5] = _sub_173;
            float _sub_174;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_174) : "f"(vload_3[6]), "f"(mk[6]));
            row_buf_0[6] = _sub_174;
            float _sub_175;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_175) : "f"(vload_3[7]), "f"(mk[7]));
            row_buf_0[7] = _sub_175;
            float _sub_176;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_176) : "f"(vload_3[8]), "f"(mk[8]));
            row_buf_0[8] = _sub_176;
            float _sub_177;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_177) : "f"(vload_3[9]), "f"(mk[9]));
            row_buf_0[9] = _sub_177;
            float _sub_178;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_178) : "f"(vload_3[10]), "f"(mk[10]));
            row_buf_0[10] = _sub_178;
            float _sub_179;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_179) : "f"(vload_3[11]), "f"(mk[11]));
            row_buf_0[11] = _sub_179;
            float _sub_180;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_180) : "f"(vload_3[12]), "f"(mk[12]));
            row_buf_0[12] = _sub_180;
            float _sub_181;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_181) : "f"(vload_3[13]), "f"(mk[13]));
            row_buf_0[13] = _sub_181;
            float _sub_182;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_182) : "f"(vload_3[14]), "f"(mk[14]));
            row_buf_0[14] = _sub_182;
            float _sub_183;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_183) : "f"(vload_3[15]), "f"(mk[15]));
            row_buf_0[15] = _sub_183;
        } else {
            row_buf_0[0] = 0.0f;
            row_buf_0[1] = 0.0f;
            row_buf_0[2] = 0.0f;
            row_buf_0[3] = 0.0f;
            row_buf_0[4] = 0.0f;
            row_buf_0[5] = 0.0f;
            row_buf_0[6] = 0.0f;
            row_buf_0[7] = 0.0f;
            row_buf_0[8] = 0.0f;
            row_buf_0[9] = 0.0f;
            row_buf_0[10] = 0.0f;
            row_buf_0[11] = 0.0f;
            row_buf_0[12] = 0.0f;
            row_buf_0[13] = 0.0f;
            row_buf_0[14] = 0.0f;
            row_buf_0[15] = 0.0f;
        }
        row_buf_0[0] = row_buf_0[0] * (sgn_hi * 0.088388346f);
        row_buf_0[1] = row_buf_0[1] * (sgn_hi * -0.088388346f);
        row_buf_0[2] = row_buf_0[2] * (sgn_hi * 0.088388346f);
        row_buf_0[3] = row_buf_0[3] * (sgn_hi * 0.088388346f);
        row_buf_0[4] = row_buf_0[4] * (sgn_hi * -0.088388346f);
        row_buf_0[5] = row_buf_0[5] * (sgn_hi * 0.088388346f);
        row_buf_0[6] = row_buf_0[6] * (sgn_hi * -0.088388346f);
        row_buf_0[7] = row_buf_0[7] * (sgn_hi * -0.088388346f);
        row_buf_0[8] = row_buf_0[8] * (sgn_hi * 0.088388346f);
        row_buf_0[9] = row_buf_0[9] * (sgn_hi * 0.088388346f);
        row_buf_0[10] = row_buf_0[10] * (sgn_hi * -0.088388346f);
        row_buf_0[11] = row_buf_0[11] * (sgn_hi * 0.088388346f);
        row_buf_0[12] = row_buf_0[12] * (sgn_hi * -0.088388346f);
        row_buf_0[13] = row_buf_0[13] * (sgn_hi * -0.088388346f);
        row_buf_0[14] = row_buf_0[14] * (sgn_hi * 0.088388346f);
        row_buf_0[15] = row_buf_0[15] * (sgn_hi * -0.088388346f);
        tmp_0[0] = row_buf_0[0] + row_buf_0[1];
        tmp_0[1] = row_buf_0[0] - row_buf_0[1];
        tmp_0[2] = row_buf_0[2] + row_buf_0[3];
        tmp_0[3] = row_buf_0[2] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[5];
        tmp_0[5] = row_buf_0[4] - row_buf_0[5];
        tmp_0[6] = row_buf_0[6] + row_buf_0[7];
        tmp_0[7] = row_buf_0[6] - row_buf_0[7];
        tmp_0[8] = row_buf_0[8] + row_buf_0[9];
        tmp_0[9] = row_buf_0[8] - row_buf_0[9];
        tmp_0[10] = row_buf_0[10] + row_buf_0[11];
        tmp_0[11] = row_buf_0[10] - row_buf_0[11];
        tmp_0[12] = row_buf_0[12] + row_buf_0[13];
        tmp_0[13] = row_buf_0[12] - row_buf_0[13];
        tmp_0[14] = row_buf_0[14] + row_buf_0[15];
        tmp_0[15] = row_buf_0[14] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        tmp_0[0] = row_buf_0[0] + row_buf_0[2];
        tmp_0[1] = row_buf_0[1] + row_buf_0[3];
        tmp_0[2] = row_buf_0[0] - row_buf_0[2];
        tmp_0[3] = row_buf_0[1] - row_buf_0[3];
        tmp_0[4] = row_buf_0[4] + row_buf_0[6];
        tmp_0[5] = row_buf_0[5] + row_buf_0[7];
        tmp_0[6] = row_buf_0[4] - row_buf_0[6];
        tmp_0[7] = row_buf_0[5] - row_buf_0[7];
        tmp_0[8] = row_buf_0[8] + row_buf_0[10];
        tmp_0[9] = row_buf_0[9] + row_buf_0[11];
        tmp_0[10] = row_buf_0[8] - row_buf_0[10];
        tmp_0[11] = row_buf_0[9] - row_buf_0[11];
        tmp_0[12] = row_buf_0[12] + row_buf_0[14];
        tmp_0[13] = row_buf_0[13] + row_buf_0[15];
        tmp_0[14] = row_buf_0[12] - row_buf_0[14];
        tmp_0[15] = row_buf_0[13] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        tmp_0[0] = row_buf_0[0] + row_buf_0[4];
        tmp_0[1] = row_buf_0[1] + row_buf_0[5];
        tmp_0[2] = row_buf_0[2] + row_buf_0[6];
        tmp_0[3] = row_buf_0[3] + row_buf_0[7];
        tmp_0[4] = row_buf_0[0] - row_buf_0[4];
        tmp_0[5] = row_buf_0[1] - row_buf_0[5];
        tmp_0[6] = row_buf_0[2] - row_buf_0[6];
        tmp_0[7] = row_buf_0[3] - row_buf_0[7];
        tmp_0[8] = row_buf_0[8] + row_buf_0[12];
        tmp_0[9] = row_buf_0[9] + row_buf_0[13];
        tmp_0[10] = row_buf_0[10] + row_buf_0[14];
        tmp_0[11] = row_buf_0[11] + row_buf_0[15];
        tmp_0[12] = row_buf_0[8] - row_buf_0[12];
        tmp_0[13] = row_buf_0[9] - row_buf_0[13];
        tmp_0[14] = row_buf_0[10] - row_buf_0[14];
        tmp_0[15] = row_buf_0[11] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        tmp_0[0] = row_buf_0[0] + row_buf_0[8];
        tmp_0[1] = row_buf_0[1] + row_buf_0[9];
        tmp_0[2] = row_buf_0[2] + row_buf_0[10];
        tmp_0[3] = row_buf_0[3] + row_buf_0[11];
        tmp_0[4] = row_buf_0[4] + row_buf_0[12];
        tmp_0[5] = row_buf_0[5] + row_buf_0[13];
        tmp_0[6] = row_buf_0[6] + row_buf_0[14];
        tmp_0[7] = row_buf_0[7] + row_buf_0[15];
        tmp_0[8] = row_buf_0[0] - row_buf_0[8];
        tmp_0[9] = row_buf_0[1] - row_buf_0[9];
        tmp_0[10] = row_buf_0[2] - row_buf_0[10];
        tmp_0[11] = row_buf_0[3] - row_buf_0[11];
        tmp_0[12] = row_buf_0[4] - row_buf_0[12];
        tmp_0[13] = row_buf_0[5] - row_buf_0[13];
        tmp_0[14] = row_buf_0[6] - row_buf_0[14];
        tmp_0[15] = row_buf_0[7] - row_buf_0[15];
        row_buf_0[0] = tmp_0[0];
        row_buf_0[1] = tmp_0[1];
        row_buf_0[2] = tmp_0[2];
        row_buf_0[3] = tmp_0[3];
        row_buf_0[4] = tmp_0[4];
        row_buf_0[5] = tmp_0[5];
        row_buf_0[6] = tmp_0[6];
        row_buf_0[7] = tmp_0[7];
        row_buf_0[8] = tmp_0[8];
        row_buf_0[9] = tmp_0[9];
        row_buf_0[10] = tmp_0[10];
        row_buf_0[11] = tmp_0[11];
        row_buf_0[12] = tmp_0[12];
        row_buf_0[13] = tmp_0[13];
        row_buf_0[14] = tmp_0[14];
        row_buf_0[15] = tmp_0[15];
        float _shfl_xor_sync_184 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 1);
        tmp_0[0] = _shfl_xor_sync_184;
        float _shfl_xor_sync_185 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 1);
        tmp_0[1] = _shfl_xor_sync_185;
        float _shfl_xor_sync_186 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 1);
        tmp_0[2] = _shfl_xor_sync_186;
        float _shfl_xor_sync_187 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 1);
        tmp_0[3] = _shfl_xor_sync_187;
        float _shfl_xor_sync_188 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 1);
        tmp_0[4] = _shfl_xor_sync_188;
        float _shfl_xor_sync_189 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 1);
        tmp_0[5] = _shfl_xor_sync_189;
        float _shfl_xor_sync_190 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 1);
        tmp_0[6] = _shfl_xor_sync_190;
        float _shfl_xor_sync_191 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 1);
        tmp_0[7] = _shfl_xor_sync_191;
        float _shfl_xor_sync_192 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[8], 1);
        tmp_0[8] = _shfl_xor_sync_192;
        float _shfl_xor_sync_193 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[9], 1);
        tmp_0[9] = _shfl_xor_sync_193;
        float _shfl_xor_sync_194 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[10], 1);
        tmp_0[10] = _shfl_xor_sync_194;
        float _shfl_xor_sync_195 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[11], 1);
        tmp_0[11] = _shfl_xor_sync_195;
        float _shfl_xor_sync_196 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[12], 1);
        tmp_0[12] = _shfl_xor_sync_196;
        float _shfl_xor_sync_197 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[13], 1);
        tmp_0[13] = _shfl_xor_sync_197;
        float _shfl_xor_sync_198 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[14], 1);
        tmp_0[14] = _shfl_xor_sync_198;
        float _shfl_xor_sync_199 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[15], 1);
        tmp_0[15] = _shfl_xor_sync_199;
        row_buf_0[0] = (((sub & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        row_buf_0[8] = (((sub & 1) == 1) ? tmp_0[8] - row_buf_0[8] : row_buf_0[8] + tmp_0[8]);
        row_buf_0[9] = (((sub & 1) == 1) ? tmp_0[9] - row_buf_0[9] : row_buf_0[9] + tmp_0[9]);
        row_buf_0[10] = (((sub & 1) == 1) ? tmp_0[10] - row_buf_0[10] : row_buf_0[10] + tmp_0[10]);
        row_buf_0[11] = (((sub & 1) == 1) ? tmp_0[11] - row_buf_0[11] : row_buf_0[11] + tmp_0[11]);
        row_buf_0[12] = (((sub & 1) == 1) ? tmp_0[12] - row_buf_0[12] : row_buf_0[12] + tmp_0[12]);
        row_buf_0[13] = (((sub & 1) == 1) ? tmp_0[13] - row_buf_0[13] : row_buf_0[13] + tmp_0[13]);
        row_buf_0[14] = (((sub & 1) == 1) ? tmp_0[14] - row_buf_0[14] : row_buf_0[14] + tmp_0[14]);
        row_buf_0[15] = (((sub & 1) == 1) ? tmp_0[15] - row_buf_0[15] : row_buf_0[15] + tmp_0[15]);
        float _shfl_xor_sync_200 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 2);
        tmp_0[0] = _shfl_xor_sync_200;
        float _shfl_xor_sync_201 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 2);
        tmp_0[1] = _shfl_xor_sync_201;
        float _shfl_xor_sync_202 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 2);
        tmp_0[2] = _shfl_xor_sync_202;
        float _shfl_xor_sync_203 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 2);
        tmp_0[3] = _shfl_xor_sync_203;
        float _shfl_xor_sync_204 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 2);
        tmp_0[4] = _shfl_xor_sync_204;
        float _shfl_xor_sync_205 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 2);
        tmp_0[5] = _shfl_xor_sync_205;
        float _shfl_xor_sync_206 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 2);
        tmp_0[6] = _shfl_xor_sync_206;
        float _shfl_xor_sync_207 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 2);
        tmp_0[7] = _shfl_xor_sync_207;
        float _shfl_xor_sync_208 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[8], 2);
        tmp_0[8] = _shfl_xor_sync_208;
        float _shfl_xor_sync_209 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[9], 2);
        tmp_0[9] = _shfl_xor_sync_209;
        float _shfl_xor_sync_210 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[10], 2);
        tmp_0[10] = _shfl_xor_sync_210;
        float _shfl_xor_sync_211 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[11], 2);
        tmp_0[11] = _shfl_xor_sync_211;
        float _shfl_xor_sync_212 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[12], 2);
        tmp_0[12] = _shfl_xor_sync_212;
        float _shfl_xor_sync_213 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[13], 2);
        tmp_0[13] = _shfl_xor_sync_213;
        float _shfl_xor_sync_214 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[14], 2);
        tmp_0[14] = _shfl_xor_sync_214;
        float _shfl_xor_sync_215 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[15], 2);
        tmp_0[15] = _shfl_xor_sync_215;
        row_buf_0[0] = (((sub >> 1 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 1 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 1 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 1 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 1 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 1 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 1 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 1 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        row_buf_0[8] = (((sub >> 1 & 1) == 1) ? tmp_0[8] - row_buf_0[8] : row_buf_0[8] + tmp_0[8]);
        row_buf_0[9] = (((sub >> 1 & 1) == 1) ? tmp_0[9] - row_buf_0[9] : row_buf_0[9] + tmp_0[9]);
        row_buf_0[10] = (((sub >> 1 & 1) == 1) ? tmp_0[10] - row_buf_0[10] : row_buf_0[10] + tmp_0[10]);
        row_buf_0[11] = (((sub >> 1 & 1) == 1) ? tmp_0[11] - row_buf_0[11] : row_buf_0[11] + tmp_0[11]);
        row_buf_0[12] = (((sub >> 1 & 1) == 1) ? tmp_0[12] - row_buf_0[12] : row_buf_0[12] + tmp_0[12]);
        row_buf_0[13] = (((sub >> 1 & 1) == 1) ? tmp_0[13] - row_buf_0[13] : row_buf_0[13] + tmp_0[13]);
        row_buf_0[14] = (((sub >> 1 & 1) == 1) ? tmp_0[14] - row_buf_0[14] : row_buf_0[14] + tmp_0[14]);
        row_buf_0[15] = (((sub >> 1 & 1) == 1) ? tmp_0[15] - row_buf_0[15] : row_buf_0[15] + tmp_0[15]);
        float _shfl_xor_sync_216 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[0], 4);
        tmp_0[0] = _shfl_xor_sync_216;
        float _shfl_xor_sync_217 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[1], 4);
        tmp_0[1] = _shfl_xor_sync_217;
        float _shfl_xor_sync_218 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[2], 4);
        tmp_0[2] = _shfl_xor_sync_218;
        float _shfl_xor_sync_219 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[3], 4);
        tmp_0[3] = _shfl_xor_sync_219;
        float _shfl_xor_sync_220 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[4], 4);
        tmp_0[4] = _shfl_xor_sync_220;
        float _shfl_xor_sync_221 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[5], 4);
        tmp_0[5] = _shfl_xor_sync_221;
        float _shfl_xor_sync_222 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[6], 4);
        tmp_0[6] = _shfl_xor_sync_222;
        float _shfl_xor_sync_223 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[7], 4);
        tmp_0[7] = _shfl_xor_sync_223;
        float _shfl_xor_sync_224 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[8], 4);
        tmp_0[8] = _shfl_xor_sync_224;
        float _shfl_xor_sync_225 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[9], 4);
        tmp_0[9] = _shfl_xor_sync_225;
        float _shfl_xor_sync_226 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[10], 4);
        tmp_0[10] = _shfl_xor_sync_226;
        float _shfl_xor_sync_227 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[11], 4);
        tmp_0[11] = _shfl_xor_sync_227;
        float _shfl_xor_sync_228 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[12], 4);
        tmp_0[12] = _shfl_xor_sync_228;
        float _shfl_xor_sync_229 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[13], 4);
        tmp_0[13] = _shfl_xor_sync_229;
        float _shfl_xor_sync_230 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[14], 4);
        tmp_0[14] = _shfl_xor_sync_230;
        float _shfl_xor_sync_231 = __shfl_xor_sync(0xFFFFFFFF, row_buf_0[15], 4);
        tmp_0[15] = _shfl_xor_sync_231;
        row_buf_0[0] = (((sub >> 2 & 1) == 1) ? tmp_0[0] - row_buf_0[0] : row_buf_0[0] + tmp_0[0]);
        row_buf_0[1] = (((sub >> 2 & 1) == 1) ? tmp_0[1] - row_buf_0[1] : row_buf_0[1] + tmp_0[1]);
        row_buf_0[2] = (((sub >> 2 & 1) == 1) ? tmp_0[2] - row_buf_0[2] : row_buf_0[2] + tmp_0[2]);
        row_buf_0[3] = (((sub >> 2 & 1) == 1) ? tmp_0[3] - row_buf_0[3] : row_buf_0[3] + tmp_0[3]);
        row_buf_0[4] = (((sub >> 2 & 1) == 1) ? tmp_0[4] - row_buf_0[4] : row_buf_0[4] + tmp_0[4]);
        row_buf_0[5] = (((sub >> 2 & 1) == 1) ? tmp_0[5] - row_buf_0[5] : row_buf_0[5] + tmp_0[5]);
        row_buf_0[6] = (((sub >> 2 & 1) == 1) ? tmp_0[6] - row_buf_0[6] : row_buf_0[6] + tmp_0[6]);
        row_buf_0[7] = (((sub >> 2 & 1) == 1) ? tmp_0[7] - row_buf_0[7] : row_buf_0[7] + tmp_0[7]);
        row_buf_0[8] = (((sub >> 2 & 1) == 1) ? tmp_0[8] - row_buf_0[8] : row_buf_0[8] + tmp_0[8]);
        row_buf_0[9] = (((sub >> 2 & 1) == 1) ? tmp_0[9] - row_buf_0[9] : row_buf_0[9] + tmp_0[9]);
        row_buf_0[10] = (((sub >> 2 & 1) == 1) ? tmp_0[10] - row_buf_0[10] : row_buf_0[10] + tmp_0[10]);
        row_buf_0[11] = (((sub >> 2 & 1) == 1) ? tmp_0[11] - row_buf_0[11] : row_buf_0[11] + tmp_0[11]);
        row_buf_0[12] = (((sub >> 2 & 1) == 1) ? tmp_0[12] - row_buf_0[12] : row_buf_0[12] + tmp_0[12]);
        row_buf_0[13] = (((sub >> 2 & 1) == 1) ? tmp_0[13] - row_buf_0[13] : row_buf_0[13] + tmp_0[13]);
        row_buf_0[14] = (((sub >> 2 & 1) == 1) ? tmp_0[14] - row_buf_0[14] : row_buf_0[14] + tmp_0[14]);
        row_buf_0[15] = (((sub >> 2 & 1) == 1) ? tmp_0[15] - row_buf_0[15] : row_buf_0[15] + tmp_0[15]);
        x_smem[(32 + trow) * 128 + col_e] = ((valid_3 == 1) ? row_buf_0[0] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 1] = ((valid_3 == 1) ? row_buf_0[1] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 2] = ((valid_3 == 1) ? row_buf_0[2] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 3] = ((valid_3 == 1) ? row_buf_0[3] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 4] = ((valid_3 == 1) ? row_buf_0[4] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 5] = ((valid_3 == 1) ? row_buf_0[5] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 6] = ((valid_3 == 1) ? row_buf_0[6] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 7] = ((valid_3 == 1) ? row_buf_0[7] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 8] = ((valid_3 == 1) ? row_buf_0[8] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 9] = ((valid_3 == 1) ? row_buf_0[9] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 10] = ((valid_3 == 1) ? row_buf_0[10] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 11] = ((valid_3 == 1) ? row_buf_0[11] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 12] = ((valid_3 == 1) ? row_buf_0[12] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 13] = ((valid_3 == 1) ? row_buf_0[13] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 14] = ((valid_3 == 1) ? row_buf_0[14] : 0.0f);
        x_smem[(32 + trow) * 128 + col_e + 15] = ((valid_3 == 1) ? row_buf_0[15] : 0.0f);
        __syncthreads();
        #pragma unroll 4
        for (int t_1 = 0; t_1 < 64; t_1++) {
            int row_off_1 = t_1 * 128;
            a_reg_0[0] = x_smem[row_off_1 + tr];
            b_reg_0[0] = x_smem[row_off_1 + tc];
            a_reg_0[1] = x_smem[row_off_1 + tr + 16];
            b_reg_0[1] = x_smem[row_off_1 + tc + 16];
            a_reg_0[2] = x_smem[row_off_1 + tr + 32];
            b_reg_0[2] = x_smem[row_off_1 + tc + 32];
            a_reg_0[3] = x_smem[row_off_1 + tr + 48];
            b_reg_0[3] = x_smem[row_off_1 + tc + 48];
            a_reg_0[4] = x_smem[row_off_1 + tr + 64];
            b_reg_0[4] = x_smem[row_off_1 + tc + 64];
            a_reg_0[5] = x_smem[row_off_1 + tr + 80];
            b_reg_0[5] = x_smem[row_off_1 + tc + 80];
            a_reg_0[6] = x_smem[row_off_1 + tr + 96];
            b_reg_0[6] = x_smem[row_off_1 + tc + 96];
            a_reg_0[7] = x_smem[row_off_1 + tr + 112];
            b_reg_0[7] = x_smem[row_off_1 + tc + 112];
            float ai_8 = a_reg_0[0];
            g_acc_0[0] = __fmaf_rn(ai_8, b_reg_0[0], g_acc_0[0]);
            g_acc_0[1] = __fmaf_rn(ai_8, b_reg_0[1], g_acc_0[1]);
            g_acc_0[2] = __fmaf_rn(ai_8, b_reg_0[2], g_acc_0[2]);
            g_acc_0[3] = __fmaf_rn(ai_8, b_reg_0[3], g_acc_0[3]);
            g_acc_0[4] = __fmaf_rn(ai_8, b_reg_0[4], g_acc_0[4]);
            g_acc_0[5] = __fmaf_rn(ai_8, b_reg_0[5], g_acc_0[5]);
            g_acc_0[6] = __fmaf_rn(ai_8, b_reg_0[6], g_acc_0[6]);
            g_acc_0[7] = __fmaf_rn(ai_8, b_reg_0[7], g_acc_0[7]);
            float ai_9 = a_reg_0[1];
            g_acc_0[8] = __fmaf_rn(ai_9, b_reg_0[0], g_acc_0[8]);
            g_acc_0[9] = __fmaf_rn(ai_9, b_reg_0[1], g_acc_0[9]);
            g_acc_0[10] = __fmaf_rn(ai_9, b_reg_0[2], g_acc_0[10]);
            g_acc_0[11] = __fmaf_rn(ai_9, b_reg_0[3], g_acc_0[11]);
            g_acc_0[12] = __fmaf_rn(ai_9, b_reg_0[4], g_acc_0[12]);
            g_acc_0[13] = __fmaf_rn(ai_9, b_reg_0[5], g_acc_0[13]);
            g_acc_0[14] = __fmaf_rn(ai_9, b_reg_0[6], g_acc_0[14]);
            g_acc_0[15] = __fmaf_rn(ai_9, b_reg_0[7], g_acc_0[15]);
            float ai_10 = a_reg_0[2];
            g_acc_0[16] = __fmaf_rn(ai_10, b_reg_0[0], g_acc_0[16]);
            g_acc_0[17] = __fmaf_rn(ai_10, b_reg_0[1], g_acc_0[17]);
            g_acc_0[18] = __fmaf_rn(ai_10, b_reg_0[2], g_acc_0[18]);
            g_acc_0[19] = __fmaf_rn(ai_10, b_reg_0[3], g_acc_0[19]);
            g_acc_0[20] = __fmaf_rn(ai_10, b_reg_0[4], g_acc_0[20]);
            g_acc_0[21] = __fmaf_rn(ai_10, b_reg_0[5], g_acc_0[21]);
            g_acc_0[22] = __fmaf_rn(ai_10, b_reg_0[6], g_acc_0[22]);
            g_acc_0[23] = __fmaf_rn(ai_10, b_reg_0[7], g_acc_0[23]);
            float ai_11 = a_reg_0[3];
            g_acc_0[24] = __fmaf_rn(ai_11, b_reg_0[0], g_acc_0[24]);
            g_acc_0[25] = __fmaf_rn(ai_11, b_reg_0[1], g_acc_0[25]);
            g_acc_0[26] = __fmaf_rn(ai_11, b_reg_0[2], g_acc_0[26]);
            g_acc_0[27] = __fmaf_rn(ai_11, b_reg_0[3], g_acc_0[27]);
            g_acc_0[28] = __fmaf_rn(ai_11, b_reg_0[4], g_acc_0[28]);
            g_acc_0[29] = __fmaf_rn(ai_11, b_reg_0[5], g_acc_0[29]);
            g_acc_0[30] = __fmaf_rn(ai_11, b_reg_0[6], g_acc_0[30]);
            g_acc_0[31] = __fmaf_rn(ai_11, b_reg_0[7], g_acc_0[31]);
            float ai_12 = a_reg_0[4];
            g_acc_0[32] = __fmaf_rn(ai_12, b_reg_0[0], g_acc_0[32]);
            g_acc_0[33] = __fmaf_rn(ai_12, b_reg_0[1], g_acc_0[33]);
            g_acc_0[34] = __fmaf_rn(ai_12, b_reg_0[2], g_acc_0[34]);
            g_acc_0[35] = __fmaf_rn(ai_12, b_reg_0[3], g_acc_0[35]);
            g_acc_0[36] = __fmaf_rn(ai_12, b_reg_0[4], g_acc_0[36]);
            g_acc_0[37] = __fmaf_rn(ai_12, b_reg_0[5], g_acc_0[37]);
            g_acc_0[38] = __fmaf_rn(ai_12, b_reg_0[6], g_acc_0[38]);
            g_acc_0[39] = __fmaf_rn(ai_12, b_reg_0[7], g_acc_0[39]);
            float ai_13 = a_reg_0[5];
            g_acc_0[40] = __fmaf_rn(ai_13, b_reg_0[0], g_acc_0[40]);
            g_acc_0[41] = __fmaf_rn(ai_13, b_reg_0[1], g_acc_0[41]);
            g_acc_0[42] = __fmaf_rn(ai_13, b_reg_0[2], g_acc_0[42]);
            g_acc_0[43] = __fmaf_rn(ai_13, b_reg_0[3], g_acc_0[43]);
            g_acc_0[44] = __fmaf_rn(ai_13, b_reg_0[4], g_acc_0[44]);
            g_acc_0[45] = __fmaf_rn(ai_13, b_reg_0[5], g_acc_0[45]);
            g_acc_0[46] = __fmaf_rn(ai_13, b_reg_0[6], g_acc_0[46]);
            g_acc_0[47] = __fmaf_rn(ai_13, b_reg_0[7], g_acc_0[47]);
            float ai_14 = a_reg_0[6];
            g_acc_0[48] = __fmaf_rn(ai_14, b_reg_0[0], g_acc_0[48]);
            g_acc_0[49] = __fmaf_rn(ai_14, b_reg_0[1], g_acc_0[49]);
            g_acc_0[50] = __fmaf_rn(ai_14, b_reg_0[2], g_acc_0[50]);
            g_acc_0[51] = __fmaf_rn(ai_14, b_reg_0[3], g_acc_0[51]);
            g_acc_0[52] = __fmaf_rn(ai_14, b_reg_0[4], g_acc_0[52]);
            g_acc_0[53] = __fmaf_rn(ai_14, b_reg_0[5], g_acc_0[53]);
            g_acc_0[54] = __fmaf_rn(ai_14, b_reg_0[6], g_acc_0[54]);
            g_acc_0[55] = __fmaf_rn(ai_14, b_reg_0[7], g_acc_0[55]);
            float ai_15 = a_reg_0[7];
            g_acc_0[56] = __fmaf_rn(ai_15, b_reg_0[0], g_acc_0[56]);
            g_acc_0[57] = __fmaf_rn(ai_15, b_reg_0[1], g_acc_0[57]);
            g_acc_0[58] = __fmaf_rn(ai_15, b_reg_0[2], g_acc_0[58]);
            g_acc_0[59] = __fmaf_rn(ai_15, b_reg_0[3], g_acc_0[59]);
            g_acc_0[60] = __fmaf_rn(ai_15, b_reg_0[4], g_acc_0[60]);
            g_acc_0[61] = __fmaf_rn(ai_15, b_reg_0[5], g_acc_0[61]);
            g_acc_0[62] = __fmaf_rn(ai_15, b_reg_0[6], g_acc_0[62]);
            g_acc_0[63] = __fmaf_rn(ai_15, b_reg_0[7], g_acc_0[63]);
        }
        __syncthreads();
    }
    if (tr == tc) {
        float dsum_1 = 0.0f;
        dsum_1 = dsum_1 + g_acc_0[0];
        dsum_1 = dsum_1 + g_acc_0[9];
        dsum_1 = dsum_1 + g_acc_0[18];
        dsum_1 = dsum_1 + g_acc_0[27];
        dsum_1 = dsum_1 + g_acc_0[36];
        dsum_1 = dsum_1 + g_acc_0[45];
        dsum_1 = dsum_1 + g_acc_0[54];
        dsum_1 = dsum_1 + g_acc_0[63];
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
    int gr_8 = tr * 128;
    int gc_64 = gr_8 + tc;
    g_smem[gc_64] = __fmaf_rn(g_acc_0[0], inv_tr_0, g_smem[gc_64]);
    int gc_65 = gr_8 + tc + 16;
    g_smem[gc_65] = __fmaf_rn(g_acc_0[1], inv_tr_0, g_smem[gc_65]);
    int gc_66 = gr_8 + tc + 32;
    g_smem[gc_66] = __fmaf_rn(g_acc_0[2], inv_tr_0, g_smem[gc_66]);
    int gc_67 = gr_8 + tc + 48;
    g_smem[gc_67] = __fmaf_rn(g_acc_0[3], inv_tr_0, g_smem[gc_67]);
    int gc_68 = gr_8 + tc + 64;
    g_smem[gc_68] = __fmaf_rn(g_acc_0[4], inv_tr_0, g_smem[gc_68]);
    int gc_69 = gr_8 + tc + 80;
    g_smem[gc_69] = __fmaf_rn(g_acc_0[5], inv_tr_0, g_smem[gc_69]);
    int gc_70 = gr_8 + tc + 96;
    g_smem[gc_70] = __fmaf_rn(g_acc_0[6], inv_tr_0, g_smem[gc_70]);
    int gc_71 = gr_8 + tc + 112;
    g_smem[gc_71] = __fmaf_rn(g_acc_0[7], inv_tr_0, g_smem[gc_71]);
    int gr_9 = (tr + 16) * 128;
    int gc_72 = gr_9 + tc;
    g_smem[gc_72] = __fmaf_rn(g_acc_0[8], inv_tr_0, g_smem[gc_72]);
    int gc_73 = gr_9 + tc + 16;
    g_smem[gc_73] = __fmaf_rn(g_acc_0[9], inv_tr_0, g_smem[gc_73]);
    int gc_74 = gr_9 + tc + 32;
    g_smem[gc_74] = __fmaf_rn(g_acc_0[10], inv_tr_0, g_smem[gc_74]);
    int gc_75 = gr_9 + tc + 48;
    g_smem[gc_75] = __fmaf_rn(g_acc_0[11], inv_tr_0, g_smem[gc_75]);
    int gc_76 = gr_9 + tc + 64;
    g_smem[gc_76] = __fmaf_rn(g_acc_0[12], inv_tr_0, g_smem[gc_76]);
    int gc_77 = gr_9 + tc + 80;
    g_smem[gc_77] = __fmaf_rn(g_acc_0[13], inv_tr_0, g_smem[gc_77]);
    int gc_78 = gr_9 + tc + 96;
    g_smem[gc_78] = __fmaf_rn(g_acc_0[14], inv_tr_0, g_smem[gc_78]);
    int gc_79 = gr_9 + tc + 112;
    g_smem[gc_79] = __fmaf_rn(g_acc_0[15], inv_tr_0, g_smem[gc_79]);
    int gr_10 = (tr + 32) * 128;
    int gc_80 = gr_10 + tc;
    g_smem[gc_80] = __fmaf_rn(g_acc_0[16], inv_tr_0, g_smem[gc_80]);
    int gc_81 = gr_10 + tc + 16;
    g_smem[gc_81] = __fmaf_rn(g_acc_0[17], inv_tr_0, g_smem[gc_81]);
    int gc_82 = gr_10 + tc + 32;
    g_smem[gc_82] = __fmaf_rn(g_acc_0[18], inv_tr_0, g_smem[gc_82]);
    int gc_83 = gr_10 + tc + 48;
    g_smem[gc_83] = __fmaf_rn(g_acc_0[19], inv_tr_0, g_smem[gc_83]);
    int gc_84 = gr_10 + tc + 64;
    g_smem[gc_84] = __fmaf_rn(g_acc_0[20], inv_tr_0, g_smem[gc_84]);
    int gc_85 = gr_10 + tc + 80;
    g_smem[gc_85] = __fmaf_rn(g_acc_0[21], inv_tr_0, g_smem[gc_85]);
    int gc_86 = gr_10 + tc + 96;
    g_smem[gc_86] = __fmaf_rn(g_acc_0[22], inv_tr_0, g_smem[gc_86]);
    int gc_87 = gr_10 + tc + 112;
    g_smem[gc_87] = __fmaf_rn(g_acc_0[23], inv_tr_0, g_smem[gc_87]);
    int gr_11 = (tr + 48) * 128;
    int gc_88 = gr_11 + tc;
    g_smem[gc_88] = __fmaf_rn(g_acc_0[24], inv_tr_0, g_smem[gc_88]);
    int gc_89 = gr_11 + tc + 16;
    g_smem[gc_89] = __fmaf_rn(g_acc_0[25], inv_tr_0, g_smem[gc_89]);
    int gc_90 = gr_11 + tc + 32;
    g_smem[gc_90] = __fmaf_rn(g_acc_0[26], inv_tr_0, g_smem[gc_90]);
    int gc_91 = gr_11 + tc + 48;
    g_smem[gc_91] = __fmaf_rn(g_acc_0[27], inv_tr_0, g_smem[gc_91]);
    int gc_92 = gr_11 + tc + 64;
    g_smem[gc_92] = __fmaf_rn(g_acc_0[28], inv_tr_0, g_smem[gc_92]);
    int gc_93 = gr_11 + tc + 80;
    g_smem[gc_93] = __fmaf_rn(g_acc_0[29], inv_tr_0, g_smem[gc_93]);
    int gc_94 = gr_11 + tc + 96;
    g_smem[gc_94] = __fmaf_rn(g_acc_0[30], inv_tr_0, g_smem[gc_94]);
    int gc_95 = gr_11 + tc + 112;
    g_smem[gc_95] = __fmaf_rn(g_acc_0[31], inv_tr_0, g_smem[gc_95]);
    int gr_12 = (tr + 64) * 128;
    int gc_96 = gr_12 + tc;
    g_smem[gc_96] = __fmaf_rn(g_acc_0[32], inv_tr_0, g_smem[gc_96]);
    int gc_97 = gr_12 + tc + 16;
    g_smem[gc_97] = __fmaf_rn(g_acc_0[33], inv_tr_0, g_smem[gc_97]);
    int gc_98 = gr_12 + tc + 32;
    g_smem[gc_98] = __fmaf_rn(g_acc_0[34], inv_tr_0, g_smem[gc_98]);
    int gc_99 = gr_12 + tc + 48;
    g_smem[gc_99] = __fmaf_rn(g_acc_0[35], inv_tr_0, g_smem[gc_99]);
    int gc_100 = gr_12 + tc + 64;
    g_smem[gc_100] = __fmaf_rn(g_acc_0[36], inv_tr_0, g_smem[gc_100]);
    int gc_101 = gr_12 + tc + 80;
    g_smem[gc_101] = __fmaf_rn(g_acc_0[37], inv_tr_0, g_smem[gc_101]);
    int gc_102 = gr_12 + tc + 96;
    g_smem[gc_102] = __fmaf_rn(g_acc_0[38], inv_tr_0, g_smem[gc_102]);
    int gc_103 = gr_12 + tc + 112;
    g_smem[gc_103] = __fmaf_rn(g_acc_0[39], inv_tr_0, g_smem[gc_103]);
    int gr_13 = (tr + 80) * 128;
    int gc_104 = gr_13 + tc;
    g_smem[gc_104] = __fmaf_rn(g_acc_0[40], inv_tr_0, g_smem[gc_104]);
    int gc_105 = gr_13 + tc + 16;
    g_smem[gc_105] = __fmaf_rn(g_acc_0[41], inv_tr_0, g_smem[gc_105]);
    int gc_106 = gr_13 + tc + 32;
    g_smem[gc_106] = __fmaf_rn(g_acc_0[42], inv_tr_0, g_smem[gc_106]);
    int gc_107 = gr_13 + tc + 48;
    g_smem[gc_107] = __fmaf_rn(g_acc_0[43], inv_tr_0, g_smem[gc_107]);
    int gc_108 = gr_13 + tc + 64;
    g_smem[gc_108] = __fmaf_rn(g_acc_0[44], inv_tr_0, g_smem[gc_108]);
    int gc_109 = gr_13 + tc + 80;
    g_smem[gc_109] = __fmaf_rn(g_acc_0[45], inv_tr_0, g_smem[gc_109]);
    int gc_110 = gr_13 + tc + 96;
    g_smem[gc_110] = __fmaf_rn(g_acc_0[46], inv_tr_0, g_smem[gc_110]);
    int gc_111 = gr_13 + tc + 112;
    g_smem[gc_111] = __fmaf_rn(g_acc_0[47], inv_tr_0, g_smem[gc_111]);
    int gr_14 = (tr + 96) * 128;
    int gc_112 = gr_14 + tc;
    g_smem[gc_112] = __fmaf_rn(g_acc_0[48], inv_tr_0, g_smem[gc_112]);
    int gc_113 = gr_14 + tc + 16;
    g_smem[gc_113] = __fmaf_rn(g_acc_0[49], inv_tr_0, g_smem[gc_113]);
    int gc_114 = gr_14 + tc + 32;
    g_smem[gc_114] = __fmaf_rn(g_acc_0[50], inv_tr_0, g_smem[gc_114]);
    int gc_115 = gr_14 + tc + 48;
    g_smem[gc_115] = __fmaf_rn(g_acc_0[51], inv_tr_0, g_smem[gc_115]);
    int gc_116 = gr_14 + tc + 64;
    g_smem[gc_116] = __fmaf_rn(g_acc_0[52], inv_tr_0, g_smem[gc_116]);
    int gc_117 = gr_14 + tc + 80;
    g_smem[gc_117] = __fmaf_rn(g_acc_0[53], inv_tr_0, g_smem[gc_117]);
    int gc_118 = gr_14 + tc + 96;
    g_smem[gc_118] = __fmaf_rn(g_acc_0[54], inv_tr_0, g_smem[gc_118]);
    int gc_119 = gr_14 + tc + 112;
    g_smem[gc_119] = __fmaf_rn(g_acc_0[55], inv_tr_0, g_smem[gc_119]);
    int gr_15 = (tr + 112) * 128;
    int gc_120 = gr_15 + tc;
    g_smem[gc_120] = __fmaf_rn(g_acc_0[56], inv_tr_0, g_smem[gc_120]);
    int gc_121 = gr_15 + tc + 16;
    g_smem[gc_121] = __fmaf_rn(g_acc_0[57], inv_tr_0, g_smem[gc_121]);
    int gc_122 = gr_15 + tc + 32;
    g_smem[gc_122] = __fmaf_rn(g_acc_0[58], inv_tr_0, g_smem[gc_122]);
    int gc_123 = gr_15 + tc + 48;
    g_smem[gc_123] = __fmaf_rn(g_acc_0[59], inv_tr_0, g_smem[gc_123]);
    int gc_124 = gr_15 + tc + 64;
    g_smem[gc_124] = __fmaf_rn(g_acc_0[60], inv_tr_0, g_smem[gc_124]);
    int gc_125 = gr_15 + tc + 80;
    g_smem[gc_125] = __fmaf_rn(g_acc_0[61], inv_tr_0, g_smem[gc_125]);
    int gc_126 = gr_15 + tc + 96;
    g_smem[gc_126] = __fmaf_rn(g_acc_0[62], inv_tr_0, g_smem[gc_126]);
    int gc_127 = gr_15 + tc + 112;
    g_smem[gc_127] = __fmaf_rn(g_acc_0[63], inv_tr_0, g_smem[gc_127]);
    __syncthreads();
    int lin_b_0 = tid;
    int row_h_0 = lin_b_0 / 32;
    int col_j_0 = lin_b_0 % 32;
    int mask_0 = row_h_0 & (col_j_0 * 5 + 3 & 127);
    int par_0 = mask_0 ^ mask_0 >> 4;
    par_0 = par_0 ^ par_0 >> 2;
    par_0 = par_0 ^ par_0 >> 1;
    b_smem[row_h_0 * 33 + col_j_0] = (((par_0 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_1 = tid + 256;
    int row_h_1 = lin_b_1 / 32;
    int col_j_1 = lin_b_1 % 32;
    int mask_1 = row_h_1 & (col_j_1 * 5 + 3 & 127);
    int par_1 = mask_1 ^ mask_1 >> 4;
    par_1 = par_1 ^ par_1 >> 2;
    par_1 = par_1 ^ par_1 >> 1;
    b_smem[row_h_1 * 33 + col_j_1] = (((par_1 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_2 = tid + 512;
    int row_h_2 = lin_b_2 / 32;
    int col_j_2 = lin_b_2 % 32;
    int mask_2 = row_h_2 & (col_j_2 * 5 + 3 & 127);
    int par_2 = mask_2 ^ mask_2 >> 4;
    par_2 = par_2 ^ par_2 >> 2;
    par_2 = par_2 ^ par_2 >> 1;
    b_smem[row_h_2 * 33 + col_j_2] = (((par_2 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_3 = tid + 768;
    int row_h_3 = lin_b_3 / 32;
    int col_j_3 = lin_b_3 % 32;
    int mask_3 = row_h_3 & (col_j_3 * 5 + 3 & 127);
    int par_3 = mask_3 ^ mask_3 >> 4;
    par_3 = par_3 ^ par_3 >> 2;
    par_3 = par_3 ^ par_3 >> 1;
    b_smem[row_h_3 * 33 + col_j_3] = (((par_3 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_4 = tid + 1024;
    int row_h_4 = lin_b_4 / 32;
    int col_j_4 = lin_b_4 % 32;
    int mask_4 = row_h_4 & (col_j_4 * 5 + 3 & 127);
    int par_4 = mask_4 ^ mask_4 >> 4;
    par_4 = par_4 ^ par_4 >> 2;
    par_4 = par_4 ^ par_4 >> 1;
    b_smem[row_h_4 * 33 + col_j_4] = (((par_4 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_5 = tid + 1280;
    int row_h_5 = lin_b_5 / 32;
    int col_j_5 = lin_b_5 % 32;
    int mask_5 = row_h_5 & (col_j_5 * 5 + 3 & 127);
    int par_5 = mask_5 ^ mask_5 >> 4;
    par_5 = par_5 ^ par_5 >> 2;
    par_5 = par_5 ^ par_5 >> 1;
    b_smem[row_h_5 * 33 + col_j_5] = (((par_5 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_6 = tid + 1536;
    int row_h_6 = lin_b_6 / 32;
    int col_j_6 = lin_b_6 % 32;
    int mask_6 = row_h_6 & (col_j_6 * 5 + 3 & 127);
    int par_6 = mask_6 ^ mask_6 >> 4;
    par_6 = par_6 ^ par_6 >> 2;
    par_6 = par_6 ^ par_6 >> 1;
    b_smem[row_h_6 * 33 + col_j_6] = (((par_6 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_7 = tid + 1792;
    int row_h_7 = lin_b_7 / 32;
    int col_j_7 = lin_b_7 % 32;
    int mask_7 = row_h_7 & (col_j_7 * 5 + 3 & 127);
    int par_7 = mask_7 ^ mask_7 >> 4;
    par_7 = par_7 ^ par_7 >> 2;
    par_7 = par_7 ^ par_7 >> 1;
    b_smem[row_h_7 * 33 + col_j_7] = (((par_7 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_8 = tid + 2048;
    int row_h_8 = lin_b_8 / 32;
    int col_j_8 = lin_b_8 % 32;
    int mask_8 = row_h_8 & (col_j_8 * 5 + 3 & 127);
    int par_8 = mask_8 ^ mask_8 >> 4;
    par_8 = par_8 ^ par_8 >> 2;
    par_8 = par_8 ^ par_8 >> 1;
    b_smem[row_h_8 * 33 + col_j_8] = (((par_8 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_9 = tid + 2304;
    int row_h_9 = lin_b_9 / 32;
    int col_j_9 = lin_b_9 % 32;
    int mask_9 = row_h_9 & (col_j_9 * 5 + 3 & 127);
    int par_9 = mask_9 ^ mask_9 >> 4;
    par_9 = par_9 ^ par_9 >> 2;
    par_9 = par_9 ^ par_9 >> 1;
    b_smem[row_h_9 * 33 + col_j_9] = (((par_9 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_10 = tid + 2560;
    int row_h_10 = lin_b_10 / 32;
    int col_j_10 = lin_b_10 % 32;
    int mask_10 = row_h_10 & (col_j_10 * 5 + 3 & 127);
    int par_10 = mask_10 ^ mask_10 >> 4;
    par_10 = par_10 ^ par_10 >> 2;
    par_10 = par_10 ^ par_10 >> 1;
    b_smem[row_h_10 * 33 + col_j_10] = (((par_10 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_11 = tid + 2816;
    int row_h_11 = lin_b_11 / 32;
    int col_j_11 = lin_b_11 % 32;
    int mask_11 = row_h_11 & (col_j_11 * 5 + 3 & 127);
    int par_11 = mask_11 ^ mask_11 >> 4;
    par_11 = par_11 ^ par_11 >> 2;
    par_11 = par_11 ^ par_11 >> 1;
    b_smem[row_h_11 * 33 + col_j_11] = (((par_11 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_12 = tid + 3072;
    int row_h_12 = lin_b_12 / 32;
    int col_j_12 = lin_b_12 % 32;
    int mask_12 = row_h_12 & (col_j_12 * 5 + 3 & 127);
    int par_12 = mask_12 ^ mask_12 >> 4;
    par_12 = par_12 ^ par_12 >> 2;
    par_12 = par_12 ^ par_12 >> 1;
    b_smem[row_h_12 * 33 + col_j_12] = (((par_12 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_13 = tid + 3328;
    int row_h_13 = lin_b_13 / 32;
    int col_j_13 = lin_b_13 % 32;
    int mask_13 = row_h_13 & (col_j_13 * 5 + 3 & 127);
    int par_13 = mask_13 ^ mask_13 >> 4;
    par_13 = par_13 ^ par_13 >> 2;
    par_13 = par_13 ^ par_13 >> 1;
    b_smem[row_h_13 * 33 + col_j_13] = (((par_13 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_14 = tid + 3584;
    int row_h_14 = lin_b_14 / 32;
    int col_j_14 = lin_b_14 % 32;
    int mask_14 = row_h_14 & (col_j_14 * 5 + 3 & 127);
    int par_14 = mask_14 ^ mask_14 >> 4;
    par_14 = par_14 ^ par_14 >> 2;
    par_14 = par_14 ^ par_14 >> 1;
    b_smem[row_h_14 * 33 + col_j_14] = (((par_14 & 1) == 1) ? -0.088388346f : 0.088388346f);
    int lin_b_15 = tid + 3840;
    int row_h_15 = lin_b_15 / 32;
    int col_j_15 = lin_b_15 % 32;
    int mask_15 = row_h_15 & (col_j_15 * 5 + 3 & 127);
    int par_15 = mask_15 ^ mask_15 >> 4;
    par_15 = par_15 ^ par_15 >> 2;
    par_15 = par_15 ^ par_15 >> 1;
    b_smem[row_h_15 * 33 + col_j_15] = (((par_15 & 1) == 1) ? -0.088388346f : 0.088388346f);
    __syncthreads();
    for (int it = 0; it < 2; it++) {
        alignas(8) float y_acc[16];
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
        for (int kk = 0; kk < 128; kk++) {
            alignas(8) float av[8];
            alignas(8) float bv[2];
            av[0] = g_smem[tr * 128 + kk];
            av[1] = g_smem[(tr + 16) * 128 + kk];
            av[2] = g_smem[(tr + 32) * 128 + kk];
            av[3] = g_smem[(tr + 48) * 128 + kk];
            av[4] = g_smem[(tr + 64) * 128 + kk];
            av[5] = g_smem[(tr + 80) * 128 + kk];
            av[6] = g_smem[(tr + 96) * 128 + kk];
            av[7] = g_smem[(tr + 112) * 128 + kk];
            bv[0] = b_smem[kk * 33 + tc];
            bv[1] = b_smem[kk * 33 + tc + 16];
            float ai_16 = av[0];
            y_acc[0] = __fmaf_rn(ai_16, bv[0], y_acc[0]);
            y_acc[1] = __fmaf_rn(ai_16, bv[1], y_acc[1]);
            float ai_17 = av[1];
            y_acc[2] = __fmaf_rn(ai_17, bv[0], y_acc[2]);
            y_acc[3] = __fmaf_rn(ai_17, bv[1], y_acc[3]);
            float ai_18 = av[2];
            y_acc[4] = __fmaf_rn(ai_18, bv[0], y_acc[4]);
            y_acc[5] = __fmaf_rn(ai_18, bv[1], y_acc[5]);
            float ai_19 = av[3];
            y_acc[6] = __fmaf_rn(ai_19, bv[0], y_acc[6]);
            y_acc[7] = __fmaf_rn(ai_19, bv[1], y_acc[7]);
            float ai_20 = av[4];
            y_acc[8] = __fmaf_rn(ai_20, bv[0], y_acc[8]);
            y_acc[9] = __fmaf_rn(ai_20, bv[1], y_acc[9]);
            float ai_21 = av[5];
            y_acc[10] = __fmaf_rn(ai_21, bv[0], y_acc[10]);
            y_acc[11] = __fmaf_rn(ai_21, bv[1], y_acc[11]);
            float ai_22 = av[6];
            y_acc[12] = __fmaf_rn(ai_22, bv[0], y_acc[12]);
            y_acc[13] = __fmaf_rn(ai_22, bv[1], y_acc[13]);
            float ai_23 = av[7];
            y_acc[14] = __fmaf_rn(ai_23, bv[0], y_acc[14]);
            y_acc[15] = __fmaf_rn(ai_23, bv[1], y_acc[15]);
        }
        int yr_0 = tr * 33;
        y_smem[yr_0 + tc] = y_acc[0];
        y_smem[yr_0 + tc + 16] = y_acc[1];
        int yr_1 = (tr + 16) * 33;
        y_smem[yr_1 + tc] = y_acc[2];
        y_smem[yr_1 + tc + 16] = y_acc[3];
        int yr_2 = (tr + 32) * 33;
        y_smem[yr_2 + tc] = y_acc[4];
        y_smem[yr_2 + tc + 16] = y_acc[5];
        int yr_3 = (tr + 48) * 33;
        y_smem[yr_3 + tc] = y_acc[6];
        y_smem[yr_3 + tc + 16] = y_acc[7];
        int yr_4 = (tr + 64) * 33;
        y_smem[yr_4 + tc] = y_acc[8];
        y_smem[yr_4 + tc + 16] = y_acc[9];
        int yr_5 = (tr + 80) * 33;
        y_smem[yr_5 + tc] = y_acc[10];
        y_smem[yr_5 + tc + 16] = y_acc[11];
        int yr_6 = (tr + 96) * 33;
        y_smem[yr_6 + tc] = y_acc[12];
        y_smem[yr_6 + tc + 16] = y_acc[13];
        int yr_7 = (tr + 112) * 33;
        y_smem[yr_7 + tc] = y_acc[14];
        y_smem[yr_7 + tc + 16] = y_acc[15];
        __syncthreads();
        int idx_s_0 = tid;
        int si_0 = idx_s_0 / 32;
        int sj_0 = idx_s_0 % 32;
        if (si_0 >= sj_0) {
            float acc_s_0 = 0.0f;
            #pragma unroll 4
            for (int dd_0 = 0; dd_0 < 128; dd_0++) {
                acc_s_0 = __fmaf_rn(y_smem[dd_0 * 33 + si_0], y_smem[dd_0 * 33 + sj_0], acc_s_0);
            }
            s_smem[si_0 * 33 + sj_0] = acc_s_0;
        }
        int idx_s_1 = tid + 256;
        int si_1 = idx_s_1 / 32;
        int sj_1 = idx_s_1 % 32;
        if (si_1 >= sj_1) {
            float acc_s_1 = 0.0f;
            #pragma unroll 4
            for (int dd_1 = 0; dd_1 < 128; dd_1++) {
                acc_s_1 = __fmaf_rn(y_smem[dd_1 * 33 + si_1], y_smem[dd_1 * 33 + sj_1], acc_s_1);
            }
            s_smem[si_1 * 33 + sj_1] = acc_s_1;
        }
        int idx_s_2 = tid + 512;
        int si_2 = idx_s_2 / 32;
        int sj_2 = idx_s_2 % 32;
        if (si_2 >= sj_2) {
            float acc_s_2 = 0.0f;
            #pragma unroll 4
            for (int dd_2 = 0; dd_2 < 128; dd_2++) {
                acc_s_2 = __fmaf_rn(y_smem[dd_2 * 33 + si_2], y_smem[dd_2 * 33 + sj_2], acc_s_2);
            }
            s_smem[si_2 * 33 + sj_2] = acc_s_2;
        }
        int idx_s_3 = tid + 768;
        int si_3 = idx_s_3 / 32;
        int sj_3 = idx_s_3 % 32;
        if (si_3 >= sj_3) {
            float acc_s_3 = 0.0f;
            #pragma unroll 4
            for (int dd_3 = 0; dd_3 < 128; dd_3++) {
                acc_s_3 = __fmaf_rn(y_smem[dd_3 * 33 + si_3], y_smem[dd_3 * 33 + sj_3], acc_s_3);
            }
            s_smem[si_3 * 33 + sj_3] = acc_s_3;
        }
        __syncthreads();
        if (warp == 0) {
            alignas(8) float s_row[32];
            s_row[0] = ((lane < 32 && 0 <= lane) ? s_smem[lane * 33] : 0.0f);
            s_row[1] = ((lane < 32 && 1 <= lane) ? s_smem[lane * 33 + 1] : 0.0f);
            s_row[2] = ((lane < 32 && 2 <= lane) ? s_smem[lane * 33 + 2] : 0.0f);
            s_row[3] = ((lane < 32 && 3 <= lane) ? s_smem[lane * 33 + 3] : 0.0f);
            s_row[4] = ((lane < 32 && 4 <= lane) ? s_smem[lane * 33 + 4] : 0.0f);
            s_row[5] = ((lane < 32 && 5 <= lane) ? s_smem[lane * 33 + 5] : 0.0f);
            s_row[6] = ((lane < 32 && 6 <= lane) ? s_smem[lane * 33 + 6] : 0.0f);
            s_row[7] = ((lane < 32 && 7 <= lane) ? s_smem[lane * 33 + 7] : 0.0f);
            s_row[8] = ((lane < 32 && 8 <= lane) ? s_smem[lane * 33 + 8] : 0.0f);
            s_row[9] = ((lane < 32 && 9 <= lane) ? s_smem[lane * 33 + 9] : 0.0f);
            s_row[10] = ((lane < 32 && 10 <= lane) ? s_smem[lane * 33 + 10] : 0.0f);
            s_row[11] = ((lane < 32 && 11 <= lane) ? s_smem[lane * 33 + 11] : 0.0f);
            s_row[12] = ((lane < 32 && 12 <= lane) ? s_smem[lane * 33 + 12] : 0.0f);
            s_row[13] = ((lane < 32 && 13 <= lane) ? s_smem[lane * 33 + 13] : 0.0f);
            s_row[14] = ((lane < 32 && 14 <= lane) ? s_smem[lane * 33 + 14] : 0.0f);
            s_row[15] = ((lane < 32 && 15 <= lane) ? s_smem[lane * 33 + 15] : 0.0f);
            s_row[16] = ((lane < 32 && 16 <= lane) ? s_smem[lane * 33 + 16] : 0.0f);
            s_row[17] = ((lane < 32 && 17 <= lane) ? s_smem[lane * 33 + 17] : 0.0f);
            s_row[18] = ((lane < 32 && 18 <= lane) ? s_smem[lane * 33 + 18] : 0.0f);
            s_row[19] = ((lane < 32 && 19 <= lane) ? s_smem[lane * 33 + 19] : 0.0f);
            s_row[20] = ((lane < 32 && 20 <= lane) ? s_smem[lane * 33 + 20] : 0.0f);
            s_row[21] = ((lane < 32 && 21 <= lane) ? s_smem[lane * 33 + 21] : 0.0f);
            s_row[22] = ((lane < 32 && 22 <= lane) ? s_smem[lane * 33 + 22] : 0.0f);
            s_row[23] = ((lane < 32 && 23 <= lane) ? s_smem[lane * 33 + 23] : 0.0f);
            s_row[24] = ((lane < 32 && 24 <= lane) ? s_smem[lane * 33 + 24] : 0.0f);
            s_row[25] = ((lane < 32 && 25 <= lane) ? s_smem[lane * 33 + 25] : 0.0f);
            s_row[26] = ((lane < 32 && 26 <= lane) ? s_smem[lane * 33 + 26] : 0.0f);
            s_row[27] = ((lane < 32 && 27 <= lane) ? s_smem[lane * 33 + 27] : 0.0f);
            s_row[28] = ((lane < 32 && 28 <= lane) ? s_smem[lane * 33 + 28] : 0.0f);
            s_row[29] = ((lane < 32 && 29 <= lane) ? s_smem[lane * 33 + 29] : 0.0f);
            s_row[30] = ((lane < 32 && 30 <= lane) ? s_smem[lane * 33 + 30] : 0.0f);
            s_row[31] = ((lane < 32 && 31 <= lane) ? s_smem[lane * 33 + 31] : 0.0f);
            float s_diag_self = ((lane < 32) ? s_smem[lane * 33 + lane] : 0.0f);
            float s_diag0 = __shfl_sync(0xFFFFFFFF, s_diag_self, 0);
            float piv_0 = __shfl_sync(0xFFFFFFFF, s_row[0], 0);
            int valid_k_0 = ((piv_0 > 1e-14f && piv_0 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_232 = rsqrtf(piv_0);
            float inv_d_0 = ((valid_k_0 == 1) ? _rsqrt_232 : 0.0f);
            float l_ik_0 = ((lane >= 0 && lane < 32 && valid_k_0 == 1) ? s_row[0] * inv_d_0 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33] = l_ik_0;
            }
            if (lane == 0) {
                red_smem[0] = inv_d_0;
            }
            float l_jk_0 = __shfl_sync(0xFFFFFFFF, l_ik_0, 1);
            if (lane >= 1 && lane < 32) {
                s_row[1] = __fmaf_rn(-l_ik_0, l_jk_0, s_row[1]);
            }
            float l_jk_1 = __shfl_sync(0xFFFFFFFF, l_ik_0, 2);
            if (lane >= 2 && lane < 32) {
                s_row[2] = __fmaf_rn(-l_ik_0, l_jk_1, s_row[2]);
            }
            float l_jk_2 = __shfl_sync(0xFFFFFFFF, l_ik_0, 3);
            if (lane >= 3 && lane < 32) {
                s_row[3] = __fmaf_rn(-l_ik_0, l_jk_2, s_row[3]);
            }
            float l_jk_3 = __shfl_sync(0xFFFFFFFF, l_ik_0, 4);
            if (lane >= 4 && lane < 32) {
                s_row[4] = __fmaf_rn(-l_ik_0, l_jk_3, s_row[4]);
            }
            float l_jk_4 = __shfl_sync(0xFFFFFFFF, l_ik_0, 5);
            if (lane >= 5 && lane < 32) {
                s_row[5] = __fmaf_rn(-l_ik_0, l_jk_4, s_row[5]);
            }
            float l_jk_5 = __shfl_sync(0xFFFFFFFF, l_ik_0, 6);
            if (lane >= 6 && lane < 32) {
                s_row[6] = __fmaf_rn(-l_ik_0, l_jk_5, s_row[6]);
            }
            float l_jk_6 = __shfl_sync(0xFFFFFFFF, l_ik_0, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_0, l_jk_6, s_row[7]);
            }
            float l_jk_7 = __shfl_sync(0xFFFFFFFF, l_ik_0, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_0, l_jk_7, s_row[8]);
            }
            float l_jk_8 = __shfl_sync(0xFFFFFFFF, l_ik_0, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_0, l_jk_8, s_row[9]);
            }
            float l_jk_9 = __shfl_sync(0xFFFFFFFF, l_ik_0, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_0, l_jk_9, s_row[10]);
            }
            float l_jk_10 = __shfl_sync(0xFFFFFFFF, l_ik_0, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_0, l_jk_10, s_row[11]);
            }
            float l_jk_11 = __shfl_sync(0xFFFFFFFF, l_ik_0, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_0, l_jk_11, s_row[12]);
            }
            float l_jk_12 = __shfl_sync(0xFFFFFFFF, l_ik_0, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_0, l_jk_12, s_row[13]);
            }
            float l_jk_13 = __shfl_sync(0xFFFFFFFF, l_ik_0, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_0, l_jk_13, s_row[14]);
            }
            float l_jk_14 = __shfl_sync(0xFFFFFFFF, l_ik_0, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_0, l_jk_14, s_row[15]);
            }
            float l_jk_15 = __shfl_sync(0xFFFFFFFF, l_ik_0, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_0, l_jk_15, s_row[16]);
            }
            float l_jk_16 = __shfl_sync(0xFFFFFFFF, l_ik_0, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_0, l_jk_16, s_row[17]);
            }
            float l_jk_17 = __shfl_sync(0xFFFFFFFF, l_ik_0, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_0, l_jk_17, s_row[18]);
            }
            float l_jk_18 = __shfl_sync(0xFFFFFFFF, l_ik_0, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_0, l_jk_18, s_row[19]);
            }
            float l_jk_19 = __shfl_sync(0xFFFFFFFF, l_ik_0, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_0, l_jk_19, s_row[20]);
            }
            float l_jk_20 = __shfl_sync(0xFFFFFFFF, l_ik_0, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_0, l_jk_20, s_row[21]);
            }
            float l_jk_21 = __shfl_sync(0xFFFFFFFF, l_ik_0, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_0, l_jk_21, s_row[22]);
            }
            float l_jk_22 = __shfl_sync(0xFFFFFFFF, l_ik_0, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_0, l_jk_22, s_row[23]);
            }
            float l_jk_23 = __shfl_sync(0xFFFFFFFF, l_ik_0, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_0, l_jk_23, s_row[24]);
            }
            float l_jk_24 = __shfl_sync(0xFFFFFFFF, l_ik_0, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_0, l_jk_24, s_row[25]);
            }
            float l_jk_25 = __shfl_sync(0xFFFFFFFF, l_ik_0, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_0, l_jk_25, s_row[26]);
            }
            float l_jk_26 = __shfl_sync(0xFFFFFFFF, l_ik_0, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_0, l_jk_26, s_row[27]);
            }
            float l_jk_27 = __shfl_sync(0xFFFFFFFF, l_ik_0, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_0, l_jk_27, s_row[28]);
            }
            float l_jk_28 = __shfl_sync(0xFFFFFFFF, l_ik_0, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_0, l_jk_28, s_row[29]);
            }
            float l_jk_29 = __shfl_sync(0xFFFFFFFF, l_ik_0, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_0, l_jk_29, s_row[30]);
            }
            float l_jk_30 = __shfl_sync(0xFFFFFFFF, l_ik_0, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_0, l_jk_30, s_row[31]);
            }
            float piv_1 = __shfl_sync(0xFFFFFFFF, s_row[1], 1);
            int valid_k_1 = ((piv_1 > 1e-14f && piv_1 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_233 = rsqrtf(piv_1);
            float inv_d_1 = ((valid_k_1 == 1) ? _rsqrt_233 : 0.0f);
            float l_ik_1 = ((lane >= 1 && lane < 32 && valid_k_1 == 1) ? s_row[1] * inv_d_1 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 1] = l_ik_1;
            }
            if (lane == 1) {
                red_smem[1] = inv_d_1;
            }
            float l_jk_31 = __shfl_sync(0xFFFFFFFF, l_ik_1, 2);
            if (lane >= 2 && lane < 32) {
                s_row[2] = __fmaf_rn(-l_ik_1, l_jk_31, s_row[2]);
            }
            float l_jk_32 = __shfl_sync(0xFFFFFFFF, l_ik_1, 3);
            if (lane >= 3 && lane < 32) {
                s_row[3] = __fmaf_rn(-l_ik_1, l_jk_32, s_row[3]);
            }
            float l_jk_33 = __shfl_sync(0xFFFFFFFF, l_ik_1, 4);
            if (lane >= 4 && lane < 32) {
                s_row[4] = __fmaf_rn(-l_ik_1, l_jk_33, s_row[4]);
            }
            float l_jk_34 = __shfl_sync(0xFFFFFFFF, l_ik_1, 5);
            if (lane >= 5 && lane < 32) {
                s_row[5] = __fmaf_rn(-l_ik_1, l_jk_34, s_row[5]);
            }
            float l_jk_35 = __shfl_sync(0xFFFFFFFF, l_ik_1, 6);
            if (lane >= 6 && lane < 32) {
                s_row[6] = __fmaf_rn(-l_ik_1, l_jk_35, s_row[6]);
            }
            float l_jk_36 = __shfl_sync(0xFFFFFFFF, l_ik_1, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_1, l_jk_36, s_row[7]);
            }
            float l_jk_37 = __shfl_sync(0xFFFFFFFF, l_ik_1, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_1, l_jk_37, s_row[8]);
            }
            float l_jk_38 = __shfl_sync(0xFFFFFFFF, l_ik_1, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_1, l_jk_38, s_row[9]);
            }
            float l_jk_39 = __shfl_sync(0xFFFFFFFF, l_ik_1, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_1, l_jk_39, s_row[10]);
            }
            float l_jk_40 = __shfl_sync(0xFFFFFFFF, l_ik_1, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_1, l_jk_40, s_row[11]);
            }
            float l_jk_41 = __shfl_sync(0xFFFFFFFF, l_ik_1, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_1, l_jk_41, s_row[12]);
            }
            float l_jk_42 = __shfl_sync(0xFFFFFFFF, l_ik_1, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_1, l_jk_42, s_row[13]);
            }
            float l_jk_43 = __shfl_sync(0xFFFFFFFF, l_ik_1, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_1, l_jk_43, s_row[14]);
            }
            float l_jk_44 = __shfl_sync(0xFFFFFFFF, l_ik_1, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_1, l_jk_44, s_row[15]);
            }
            float l_jk_45 = __shfl_sync(0xFFFFFFFF, l_ik_1, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_1, l_jk_45, s_row[16]);
            }
            float l_jk_46 = __shfl_sync(0xFFFFFFFF, l_ik_1, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_1, l_jk_46, s_row[17]);
            }
            float l_jk_47 = __shfl_sync(0xFFFFFFFF, l_ik_1, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_1, l_jk_47, s_row[18]);
            }
            float l_jk_48 = __shfl_sync(0xFFFFFFFF, l_ik_1, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_1, l_jk_48, s_row[19]);
            }
            float l_jk_49 = __shfl_sync(0xFFFFFFFF, l_ik_1, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_1, l_jk_49, s_row[20]);
            }
            float l_jk_50 = __shfl_sync(0xFFFFFFFF, l_ik_1, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_1, l_jk_50, s_row[21]);
            }
            float l_jk_51 = __shfl_sync(0xFFFFFFFF, l_ik_1, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_1, l_jk_51, s_row[22]);
            }
            float l_jk_52 = __shfl_sync(0xFFFFFFFF, l_ik_1, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_1, l_jk_52, s_row[23]);
            }
            float l_jk_53 = __shfl_sync(0xFFFFFFFF, l_ik_1, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_1, l_jk_53, s_row[24]);
            }
            float l_jk_54 = __shfl_sync(0xFFFFFFFF, l_ik_1, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_1, l_jk_54, s_row[25]);
            }
            float l_jk_55 = __shfl_sync(0xFFFFFFFF, l_ik_1, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_1, l_jk_55, s_row[26]);
            }
            float l_jk_56 = __shfl_sync(0xFFFFFFFF, l_ik_1, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_1, l_jk_56, s_row[27]);
            }
            float l_jk_57 = __shfl_sync(0xFFFFFFFF, l_ik_1, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_1, l_jk_57, s_row[28]);
            }
            float l_jk_58 = __shfl_sync(0xFFFFFFFF, l_ik_1, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_1, l_jk_58, s_row[29]);
            }
            float l_jk_59 = __shfl_sync(0xFFFFFFFF, l_ik_1, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_1, l_jk_59, s_row[30]);
            }
            float l_jk_60 = __shfl_sync(0xFFFFFFFF, l_ik_1, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_1, l_jk_60, s_row[31]);
            }
            float piv_2 = __shfl_sync(0xFFFFFFFF, s_row[2], 2);
            int valid_k_2 = ((piv_2 > 1e-14f && piv_2 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_234 = rsqrtf(piv_2);
            float inv_d_2 = ((valid_k_2 == 1) ? _rsqrt_234 : 0.0f);
            float l_ik_2 = ((lane >= 2 && lane < 32 && valid_k_2 == 1) ? s_row[2] * inv_d_2 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 2] = l_ik_2;
            }
            if (lane == 2) {
                red_smem[2] = inv_d_2;
            }
            float l_jk_61 = __shfl_sync(0xFFFFFFFF, l_ik_2, 3);
            if (lane >= 3 && lane < 32) {
                s_row[3] = __fmaf_rn(-l_ik_2, l_jk_61, s_row[3]);
            }
            float l_jk_62 = __shfl_sync(0xFFFFFFFF, l_ik_2, 4);
            if (lane >= 4 && lane < 32) {
                s_row[4] = __fmaf_rn(-l_ik_2, l_jk_62, s_row[4]);
            }
            float l_jk_63 = __shfl_sync(0xFFFFFFFF, l_ik_2, 5);
            if (lane >= 5 && lane < 32) {
                s_row[5] = __fmaf_rn(-l_ik_2, l_jk_63, s_row[5]);
            }
            float l_jk_64 = __shfl_sync(0xFFFFFFFF, l_ik_2, 6);
            if (lane >= 6 && lane < 32) {
                s_row[6] = __fmaf_rn(-l_ik_2, l_jk_64, s_row[6]);
            }
            float l_jk_65 = __shfl_sync(0xFFFFFFFF, l_ik_2, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_2, l_jk_65, s_row[7]);
            }
            float l_jk_66 = __shfl_sync(0xFFFFFFFF, l_ik_2, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_2, l_jk_66, s_row[8]);
            }
            float l_jk_67 = __shfl_sync(0xFFFFFFFF, l_ik_2, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_2, l_jk_67, s_row[9]);
            }
            float l_jk_68 = __shfl_sync(0xFFFFFFFF, l_ik_2, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_2, l_jk_68, s_row[10]);
            }
            float l_jk_69 = __shfl_sync(0xFFFFFFFF, l_ik_2, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_2, l_jk_69, s_row[11]);
            }
            float l_jk_70 = __shfl_sync(0xFFFFFFFF, l_ik_2, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_2, l_jk_70, s_row[12]);
            }
            float l_jk_71 = __shfl_sync(0xFFFFFFFF, l_ik_2, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_2, l_jk_71, s_row[13]);
            }
            float l_jk_72 = __shfl_sync(0xFFFFFFFF, l_ik_2, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_2, l_jk_72, s_row[14]);
            }
            float l_jk_73 = __shfl_sync(0xFFFFFFFF, l_ik_2, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_2, l_jk_73, s_row[15]);
            }
            float l_jk_74 = __shfl_sync(0xFFFFFFFF, l_ik_2, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_2, l_jk_74, s_row[16]);
            }
            float l_jk_75 = __shfl_sync(0xFFFFFFFF, l_ik_2, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_2, l_jk_75, s_row[17]);
            }
            float l_jk_76 = __shfl_sync(0xFFFFFFFF, l_ik_2, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_2, l_jk_76, s_row[18]);
            }
            float l_jk_77 = __shfl_sync(0xFFFFFFFF, l_ik_2, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_2, l_jk_77, s_row[19]);
            }
            float l_jk_78 = __shfl_sync(0xFFFFFFFF, l_ik_2, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_2, l_jk_78, s_row[20]);
            }
            float l_jk_79 = __shfl_sync(0xFFFFFFFF, l_ik_2, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_2, l_jk_79, s_row[21]);
            }
            float l_jk_80 = __shfl_sync(0xFFFFFFFF, l_ik_2, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_2, l_jk_80, s_row[22]);
            }
            float l_jk_81 = __shfl_sync(0xFFFFFFFF, l_ik_2, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_2, l_jk_81, s_row[23]);
            }
            float l_jk_82 = __shfl_sync(0xFFFFFFFF, l_ik_2, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_2, l_jk_82, s_row[24]);
            }
            float l_jk_83 = __shfl_sync(0xFFFFFFFF, l_ik_2, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_2, l_jk_83, s_row[25]);
            }
            float l_jk_84 = __shfl_sync(0xFFFFFFFF, l_ik_2, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_2, l_jk_84, s_row[26]);
            }
            float l_jk_85 = __shfl_sync(0xFFFFFFFF, l_ik_2, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_2, l_jk_85, s_row[27]);
            }
            float l_jk_86 = __shfl_sync(0xFFFFFFFF, l_ik_2, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_2, l_jk_86, s_row[28]);
            }
            float l_jk_87 = __shfl_sync(0xFFFFFFFF, l_ik_2, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_2, l_jk_87, s_row[29]);
            }
            float l_jk_88 = __shfl_sync(0xFFFFFFFF, l_ik_2, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_2, l_jk_88, s_row[30]);
            }
            float l_jk_89 = __shfl_sync(0xFFFFFFFF, l_ik_2, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_2, l_jk_89, s_row[31]);
            }
            float piv_3 = __shfl_sync(0xFFFFFFFF, s_row[3], 3);
            int valid_k_3 = ((piv_3 > 1e-14f && piv_3 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_235 = rsqrtf(piv_3);
            float inv_d_3 = ((valid_k_3 == 1) ? _rsqrt_235 : 0.0f);
            float l_ik_3 = ((lane >= 3 && lane < 32 && valid_k_3 == 1) ? s_row[3] * inv_d_3 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 3] = l_ik_3;
            }
            if (lane == 3) {
                red_smem[3] = inv_d_3;
            }
            float l_jk_90 = __shfl_sync(0xFFFFFFFF, l_ik_3, 4);
            if (lane >= 4 && lane < 32) {
                s_row[4] = __fmaf_rn(-l_ik_3, l_jk_90, s_row[4]);
            }
            float l_jk_91 = __shfl_sync(0xFFFFFFFF, l_ik_3, 5);
            if (lane >= 5 && lane < 32) {
                s_row[5] = __fmaf_rn(-l_ik_3, l_jk_91, s_row[5]);
            }
            float l_jk_92 = __shfl_sync(0xFFFFFFFF, l_ik_3, 6);
            if (lane >= 6 && lane < 32) {
                s_row[6] = __fmaf_rn(-l_ik_3, l_jk_92, s_row[6]);
            }
            float l_jk_93 = __shfl_sync(0xFFFFFFFF, l_ik_3, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_3, l_jk_93, s_row[7]);
            }
            float l_jk_94 = __shfl_sync(0xFFFFFFFF, l_ik_3, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_3, l_jk_94, s_row[8]);
            }
            float l_jk_95 = __shfl_sync(0xFFFFFFFF, l_ik_3, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_3, l_jk_95, s_row[9]);
            }
            float l_jk_96 = __shfl_sync(0xFFFFFFFF, l_ik_3, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_3, l_jk_96, s_row[10]);
            }
            float l_jk_97 = __shfl_sync(0xFFFFFFFF, l_ik_3, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_3, l_jk_97, s_row[11]);
            }
            float l_jk_98 = __shfl_sync(0xFFFFFFFF, l_ik_3, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_3, l_jk_98, s_row[12]);
            }
            float l_jk_99 = __shfl_sync(0xFFFFFFFF, l_ik_3, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_3, l_jk_99, s_row[13]);
            }
            float l_jk_100 = __shfl_sync(0xFFFFFFFF, l_ik_3, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_3, l_jk_100, s_row[14]);
            }
            float l_jk_101 = __shfl_sync(0xFFFFFFFF, l_ik_3, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_3, l_jk_101, s_row[15]);
            }
            float l_jk_102 = __shfl_sync(0xFFFFFFFF, l_ik_3, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_3, l_jk_102, s_row[16]);
            }
            float l_jk_103 = __shfl_sync(0xFFFFFFFF, l_ik_3, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_3, l_jk_103, s_row[17]);
            }
            float l_jk_104 = __shfl_sync(0xFFFFFFFF, l_ik_3, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_3, l_jk_104, s_row[18]);
            }
            float l_jk_105 = __shfl_sync(0xFFFFFFFF, l_ik_3, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_3, l_jk_105, s_row[19]);
            }
            float l_jk_106 = __shfl_sync(0xFFFFFFFF, l_ik_3, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_3, l_jk_106, s_row[20]);
            }
            float l_jk_107 = __shfl_sync(0xFFFFFFFF, l_ik_3, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_3, l_jk_107, s_row[21]);
            }
            float l_jk_108 = __shfl_sync(0xFFFFFFFF, l_ik_3, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_3, l_jk_108, s_row[22]);
            }
            float l_jk_109 = __shfl_sync(0xFFFFFFFF, l_ik_3, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_3, l_jk_109, s_row[23]);
            }
            float l_jk_110 = __shfl_sync(0xFFFFFFFF, l_ik_3, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_3, l_jk_110, s_row[24]);
            }
            float l_jk_111 = __shfl_sync(0xFFFFFFFF, l_ik_3, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_3, l_jk_111, s_row[25]);
            }
            float l_jk_112 = __shfl_sync(0xFFFFFFFF, l_ik_3, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_3, l_jk_112, s_row[26]);
            }
            float l_jk_113 = __shfl_sync(0xFFFFFFFF, l_ik_3, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_3, l_jk_113, s_row[27]);
            }
            float l_jk_114 = __shfl_sync(0xFFFFFFFF, l_ik_3, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_3, l_jk_114, s_row[28]);
            }
            float l_jk_115 = __shfl_sync(0xFFFFFFFF, l_ik_3, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_3, l_jk_115, s_row[29]);
            }
            float l_jk_116 = __shfl_sync(0xFFFFFFFF, l_ik_3, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_3, l_jk_116, s_row[30]);
            }
            float l_jk_117 = __shfl_sync(0xFFFFFFFF, l_ik_3, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_3, l_jk_117, s_row[31]);
            }
            float piv_4 = __shfl_sync(0xFFFFFFFF, s_row[4], 4);
            int valid_k_4 = ((piv_4 > 1e-14f && piv_4 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_236 = rsqrtf(piv_4);
            float inv_d_4 = ((valid_k_4 == 1) ? _rsqrt_236 : 0.0f);
            float l_ik_4 = ((lane >= 4 && lane < 32 && valid_k_4 == 1) ? s_row[4] * inv_d_4 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 4] = l_ik_4;
            }
            if (lane == 4) {
                red_smem[4] = inv_d_4;
            }
            float l_jk_118 = __shfl_sync(0xFFFFFFFF, l_ik_4, 5);
            if (lane >= 5 && lane < 32) {
                s_row[5] = __fmaf_rn(-l_ik_4, l_jk_118, s_row[5]);
            }
            float l_jk_119 = __shfl_sync(0xFFFFFFFF, l_ik_4, 6);
            if (lane >= 6 && lane < 32) {
                s_row[6] = __fmaf_rn(-l_ik_4, l_jk_119, s_row[6]);
            }
            float l_jk_120 = __shfl_sync(0xFFFFFFFF, l_ik_4, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_4, l_jk_120, s_row[7]);
            }
            float l_jk_121 = __shfl_sync(0xFFFFFFFF, l_ik_4, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_4, l_jk_121, s_row[8]);
            }
            float l_jk_122 = __shfl_sync(0xFFFFFFFF, l_ik_4, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_4, l_jk_122, s_row[9]);
            }
            float l_jk_123 = __shfl_sync(0xFFFFFFFF, l_ik_4, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_4, l_jk_123, s_row[10]);
            }
            float l_jk_124 = __shfl_sync(0xFFFFFFFF, l_ik_4, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_4, l_jk_124, s_row[11]);
            }
            float l_jk_125 = __shfl_sync(0xFFFFFFFF, l_ik_4, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_4, l_jk_125, s_row[12]);
            }
            float l_jk_126 = __shfl_sync(0xFFFFFFFF, l_ik_4, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_4, l_jk_126, s_row[13]);
            }
            float l_jk_127 = __shfl_sync(0xFFFFFFFF, l_ik_4, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_4, l_jk_127, s_row[14]);
            }
            float l_jk_128 = __shfl_sync(0xFFFFFFFF, l_ik_4, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_4, l_jk_128, s_row[15]);
            }
            float l_jk_129 = __shfl_sync(0xFFFFFFFF, l_ik_4, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_4, l_jk_129, s_row[16]);
            }
            float l_jk_130 = __shfl_sync(0xFFFFFFFF, l_ik_4, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_4, l_jk_130, s_row[17]);
            }
            float l_jk_131 = __shfl_sync(0xFFFFFFFF, l_ik_4, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_4, l_jk_131, s_row[18]);
            }
            float l_jk_132 = __shfl_sync(0xFFFFFFFF, l_ik_4, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_4, l_jk_132, s_row[19]);
            }
            float l_jk_133 = __shfl_sync(0xFFFFFFFF, l_ik_4, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_4, l_jk_133, s_row[20]);
            }
            float l_jk_134 = __shfl_sync(0xFFFFFFFF, l_ik_4, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_4, l_jk_134, s_row[21]);
            }
            float l_jk_135 = __shfl_sync(0xFFFFFFFF, l_ik_4, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_4, l_jk_135, s_row[22]);
            }
            float l_jk_136 = __shfl_sync(0xFFFFFFFF, l_ik_4, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_4, l_jk_136, s_row[23]);
            }
            float l_jk_137 = __shfl_sync(0xFFFFFFFF, l_ik_4, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_4, l_jk_137, s_row[24]);
            }
            float l_jk_138 = __shfl_sync(0xFFFFFFFF, l_ik_4, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_4, l_jk_138, s_row[25]);
            }
            float l_jk_139 = __shfl_sync(0xFFFFFFFF, l_ik_4, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_4, l_jk_139, s_row[26]);
            }
            float l_jk_140 = __shfl_sync(0xFFFFFFFF, l_ik_4, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_4, l_jk_140, s_row[27]);
            }
            float l_jk_141 = __shfl_sync(0xFFFFFFFF, l_ik_4, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_4, l_jk_141, s_row[28]);
            }
            float l_jk_142 = __shfl_sync(0xFFFFFFFF, l_ik_4, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_4, l_jk_142, s_row[29]);
            }
            float l_jk_143 = __shfl_sync(0xFFFFFFFF, l_ik_4, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_4, l_jk_143, s_row[30]);
            }
            float l_jk_144 = __shfl_sync(0xFFFFFFFF, l_ik_4, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_4, l_jk_144, s_row[31]);
            }
            float piv_5 = __shfl_sync(0xFFFFFFFF, s_row[5], 5);
            int valid_k_5 = ((piv_5 > 1e-14f && piv_5 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_237 = rsqrtf(piv_5);
            float inv_d_5 = ((valid_k_5 == 1) ? _rsqrt_237 : 0.0f);
            float l_ik_5 = ((lane >= 5 && lane < 32 && valid_k_5 == 1) ? s_row[5] * inv_d_5 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 5] = l_ik_5;
            }
            if (lane == 5) {
                red_smem[5] = inv_d_5;
            }
            float l_jk_145 = __shfl_sync(0xFFFFFFFF, l_ik_5, 6);
            if (lane >= 6 && lane < 32) {
                s_row[6] = __fmaf_rn(-l_ik_5, l_jk_145, s_row[6]);
            }
            float l_jk_146 = __shfl_sync(0xFFFFFFFF, l_ik_5, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_5, l_jk_146, s_row[7]);
            }
            float l_jk_147 = __shfl_sync(0xFFFFFFFF, l_ik_5, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_5, l_jk_147, s_row[8]);
            }
            float l_jk_148 = __shfl_sync(0xFFFFFFFF, l_ik_5, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_5, l_jk_148, s_row[9]);
            }
            float l_jk_149 = __shfl_sync(0xFFFFFFFF, l_ik_5, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_5, l_jk_149, s_row[10]);
            }
            float l_jk_150 = __shfl_sync(0xFFFFFFFF, l_ik_5, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_5, l_jk_150, s_row[11]);
            }
            float l_jk_151 = __shfl_sync(0xFFFFFFFF, l_ik_5, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_5, l_jk_151, s_row[12]);
            }
            float l_jk_152 = __shfl_sync(0xFFFFFFFF, l_ik_5, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_5, l_jk_152, s_row[13]);
            }
            float l_jk_153 = __shfl_sync(0xFFFFFFFF, l_ik_5, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_5, l_jk_153, s_row[14]);
            }
            float l_jk_154 = __shfl_sync(0xFFFFFFFF, l_ik_5, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_5, l_jk_154, s_row[15]);
            }
            float l_jk_155 = __shfl_sync(0xFFFFFFFF, l_ik_5, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_5, l_jk_155, s_row[16]);
            }
            float l_jk_156 = __shfl_sync(0xFFFFFFFF, l_ik_5, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_5, l_jk_156, s_row[17]);
            }
            float l_jk_157 = __shfl_sync(0xFFFFFFFF, l_ik_5, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_5, l_jk_157, s_row[18]);
            }
            float l_jk_158 = __shfl_sync(0xFFFFFFFF, l_ik_5, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_5, l_jk_158, s_row[19]);
            }
            float l_jk_159 = __shfl_sync(0xFFFFFFFF, l_ik_5, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_5, l_jk_159, s_row[20]);
            }
            float l_jk_160 = __shfl_sync(0xFFFFFFFF, l_ik_5, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_5, l_jk_160, s_row[21]);
            }
            float l_jk_161 = __shfl_sync(0xFFFFFFFF, l_ik_5, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_5, l_jk_161, s_row[22]);
            }
            float l_jk_162 = __shfl_sync(0xFFFFFFFF, l_ik_5, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_5, l_jk_162, s_row[23]);
            }
            float l_jk_163 = __shfl_sync(0xFFFFFFFF, l_ik_5, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_5, l_jk_163, s_row[24]);
            }
            float l_jk_164 = __shfl_sync(0xFFFFFFFF, l_ik_5, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_5, l_jk_164, s_row[25]);
            }
            float l_jk_165 = __shfl_sync(0xFFFFFFFF, l_ik_5, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_5, l_jk_165, s_row[26]);
            }
            float l_jk_166 = __shfl_sync(0xFFFFFFFF, l_ik_5, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_5, l_jk_166, s_row[27]);
            }
            float l_jk_167 = __shfl_sync(0xFFFFFFFF, l_ik_5, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_5, l_jk_167, s_row[28]);
            }
            float l_jk_168 = __shfl_sync(0xFFFFFFFF, l_ik_5, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_5, l_jk_168, s_row[29]);
            }
            float l_jk_169 = __shfl_sync(0xFFFFFFFF, l_ik_5, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_5, l_jk_169, s_row[30]);
            }
            float l_jk_170 = __shfl_sync(0xFFFFFFFF, l_ik_5, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_5, l_jk_170, s_row[31]);
            }
            float piv_6 = __shfl_sync(0xFFFFFFFF, s_row[6], 6);
            int valid_k_6 = ((piv_6 > 1e-14f && piv_6 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_238 = rsqrtf(piv_6);
            float inv_d_6 = ((valid_k_6 == 1) ? _rsqrt_238 : 0.0f);
            float l_ik_6 = ((lane >= 6 && lane < 32 && valid_k_6 == 1) ? s_row[6] * inv_d_6 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 6] = l_ik_6;
            }
            if (lane == 6) {
                red_smem[6] = inv_d_6;
            }
            float l_jk_171 = __shfl_sync(0xFFFFFFFF, l_ik_6, 7);
            if (lane >= 7 && lane < 32) {
                s_row[7] = __fmaf_rn(-l_ik_6, l_jk_171, s_row[7]);
            }
            float l_jk_172 = __shfl_sync(0xFFFFFFFF, l_ik_6, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_6, l_jk_172, s_row[8]);
            }
            float l_jk_173 = __shfl_sync(0xFFFFFFFF, l_ik_6, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_6, l_jk_173, s_row[9]);
            }
            float l_jk_174 = __shfl_sync(0xFFFFFFFF, l_ik_6, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_6, l_jk_174, s_row[10]);
            }
            float l_jk_175 = __shfl_sync(0xFFFFFFFF, l_ik_6, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_6, l_jk_175, s_row[11]);
            }
            float l_jk_176 = __shfl_sync(0xFFFFFFFF, l_ik_6, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_6, l_jk_176, s_row[12]);
            }
            float l_jk_177 = __shfl_sync(0xFFFFFFFF, l_ik_6, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_6, l_jk_177, s_row[13]);
            }
            float l_jk_178 = __shfl_sync(0xFFFFFFFF, l_ik_6, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_6, l_jk_178, s_row[14]);
            }
            float l_jk_179 = __shfl_sync(0xFFFFFFFF, l_ik_6, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_6, l_jk_179, s_row[15]);
            }
            float l_jk_180 = __shfl_sync(0xFFFFFFFF, l_ik_6, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_6, l_jk_180, s_row[16]);
            }
            float l_jk_181 = __shfl_sync(0xFFFFFFFF, l_ik_6, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_6, l_jk_181, s_row[17]);
            }
            float l_jk_182 = __shfl_sync(0xFFFFFFFF, l_ik_6, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_6, l_jk_182, s_row[18]);
            }
            float l_jk_183 = __shfl_sync(0xFFFFFFFF, l_ik_6, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_6, l_jk_183, s_row[19]);
            }
            float l_jk_184 = __shfl_sync(0xFFFFFFFF, l_ik_6, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_6, l_jk_184, s_row[20]);
            }
            float l_jk_185 = __shfl_sync(0xFFFFFFFF, l_ik_6, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_6, l_jk_185, s_row[21]);
            }
            float l_jk_186 = __shfl_sync(0xFFFFFFFF, l_ik_6, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_6, l_jk_186, s_row[22]);
            }
            float l_jk_187 = __shfl_sync(0xFFFFFFFF, l_ik_6, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_6, l_jk_187, s_row[23]);
            }
            float l_jk_188 = __shfl_sync(0xFFFFFFFF, l_ik_6, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_6, l_jk_188, s_row[24]);
            }
            float l_jk_189 = __shfl_sync(0xFFFFFFFF, l_ik_6, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_6, l_jk_189, s_row[25]);
            }
            float l_jk_190 = __shfl_sync(0xFFFFFFFF, l_ik_6, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_6, l_jk_190, s_row[26]);
            }
            float l_jk_191 = __shfl_sync(0xFFFFFFFF, l_ik_6, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_6, l_jk_191, s_row[27]);
            }
            float l_jk_192 = __shfl_sync(0xFFFFFFFF, l_ik_6, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_6, l_jk_192, s_row[28]);
            }
            float l_jk_193 = __shfl_sync(0xFFFFFFFF, l_ik_6, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_6, l_jk_193, s_row[29]);
            }
            float l_jk_194 = __shfl_sync(0xFFFFFFFF, l_ik_6, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_6, l_jk_194, s_row[30]);
            }
            float l_jk_195 = __shfl_sync(0xFFFFFFFF, l_ik_6, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_6, l_jk_195, s_row[31]);
            }
            float piv_7 = __shfl_sync(0xFFFFFFFF, s_row[7], 7);
            int valid_k_7 = ((piv_7 > 1e-14f && piv_7 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_239 = rsqrtf(piv_7);
            float inv_d_7 = ((valid_k_7 == 1) ? _rsqrt_239 : 0.0f);
            float l_ik_7 = ((lane >= 7 && lane < 32 && valid_k_7 == 1) ? s_row[7] * inv_d_7 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 7] = l_ik_7;
            }
            if (lane == 7) {
                red_smem[7] = inv_d_7;
            }
            float l_jk_196 = __shfl_sync(0xFFFFFFFF, l_ik_7, 8);
            if (lane >= 8 && lane < 32) {
                s_row[8] = __fmaf_rn(-l_ik_7, l_jk_196, s_row[8]);
            }
            float l_jk_197 = __shfl_sync(0xFFFFFFFF, l_ik_7, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_7, l_jk_197, s_row[9]);
            }
            float l_jk_198 = __shfl_sync(0xFFFFFFFF, l_ik_7, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_7, l_jk_198, s_row[10]);
            }
            float l_jk_199 = __shfl_sync(0xFFFFFFFF, l_ik_7, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_7, l_jk_199, s_row[11]);
            }
            float l_jk_200 = __shfl_sync(0xFFFFFFFF, l_ik_7, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_7, l_jk_200, s_row[12]);
            }
            float l_jk_201 = __shfl_sync(0xFFFFFFFF, l_ik_7, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_7, l_jk_201, s_row[13]);
            }
            float l_jk_202 = __shfl_sync(0xFFFFFFFF, l_ik_7, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_7, l_jk_202, s_row[14]);
            }
            float l_jk_203 = __shfl_sync(0xFFFFFFFF, l_ik_7, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_7, l_jk_203, s_row[15]);
            }
            float l_jk_204 = __shfl_sync(0xFFFFFFFF, l_ik_7, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_7, l_jk_204, s_row[16]);
            }
            float l_jk_205 = __shfl_sync(0xFFFFFFFF, l_ik_7, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_7, l_jk_205, s_row[17]);
            }
            float l_jk_206 = __shfl_sync(0xFFFFFFFF, l_ik_7, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_7, l_jk_206, s_row[18]);
            }
            float l_jk_207 = __shfl_sync(0xFFFFFFFF, l_ik_7, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_7, l_jk_207, s_row[19]);
            }
            float l_jk_208 = __shfl_sync(0xFFFFFFFF, l_ik_7, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_7, l_jk_208, s_row[20]);
            }
            float l_jk_209 = __shfl_sync(0xFFFFFFFF, l_ik_7, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_7, l_jk_209, s_row[21]);
            }
            float l_jk_210 = __shfl_sync(0xFFFFFFFF, l_ik_7, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_7, l_jk_210, s_row[22]);
            }
            float l_jk_211 = __shfl_sync(0xFFFFFFFF, l_ik_7, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_7, l_jk_211, s_row[23]);
            }
            float l_jk_212 = __shfl_sync(0xFFFFFFFF, l_ik_7, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_7, l_jk_212, s_row[24]);
            }
            float l_jk_213 = __shfl_sync(0xFFFFFFFF, l_ik_7, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_7, l_jk_213, s_row[25]);
            }
            float l_jk_214 = __shfl_sync(0xFFFFFFFF, l_ik_7, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_7, l_jk_214, s_row[26]);
            }
            float l_jk_215 = __shfl_sync(0xFFFFFFFF, l_ik_7, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_7, l_jk_215, s_row[27]);
            }
            float l_jk_216 = __shfl_sync(0xFFFFFFFF, l_ik_7, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_7, l_jk_216, s_row[28]);
            }
            float l_jk_217 = __shfl_sync(0xFFFFFFFF, l_ik_7, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_7, l_jk_217, s_row[29]);
            }
            float l_jk_218 = __shfl_sync(0xFFFFFFFF, l_ik_7, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_7, l_jk_218, s_row[30]);
            }
            float l_jk_219 = __shfl_sync(0xFFFFFFFF, l_ik_7, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_7, l_jk_219, s_row[31]);
            }
            float piv_8 = __shfl_sync(0xFFFFFFFF, s_row[8], 8);
            int valid_k_8 = ((piv_8 > 1e-14f && piv_8 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_240 = rsqrtf(piv_8);
            float inv_d_8 = ((valid_k_8 == 1) ? _rsqrt_240 : 0.0f);
            float l_ik_8 = ((lane >= 8 && lane < 32 && valid_k_8 == 1) ? s_row[8] * inv_d_8 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 8] = l_ik_8;
            }
            if (lane == 8) {
                red_smem[8] = inv_d_8;
            }
            float l_jk_220 = __shfl_sync(0xFFFFFFFF, l_ik_8, 9);
            if (lane >= 9 && lane < 32) {
                s_row[9] = __fmaf_rn(-l_ik_8, l_jk_220, s_row[9]);
            }
            float l_jk_221 = __shfl_sync(0xFFFFFFFF, l_ik_8, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_8, l_jk_221, s_row[10]);
            }
            float l_jk_222 = __shfl_sync(0xFFFFFFFF, l_ik_8, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_8, l_jk_222, s_row[11]);
            }
            float l_jk_223 = __shfl_sync(0xFFFFFFFF, l_ik_8, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_8, l_jk_223, s_row[12]);
            }
            float l_jk_224 = __shfl_sync(0xFFFFFFFF, l_ik_8, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_8, l_jk_224, s_row[13]);
            }
            float l_jk_225 = __shfl_sync(0xFFFFFFFF, l_ik_8, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_8, l_jk_225, s_row[14]);
            }
            float l_jk_226 = __shfl_sync(0xFFFFFFFF, l_ik_8, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_8, l_jk_226, s_row[15]);
            }
            float l_jk_227 = __shfl_sync(0xFFFFFFFF, l_ik_8, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_8, l_jk_227, s_row[16]);
            }
            float l_jk_228 = __shfl_sync(0xFFFFFFFF, l_ik_8, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_8, l_jk_228, s_row[17]);
            }
            float l_jk_229 = __shfl_sync(0xFFFFFFFF, l_ik_8, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_8, l_jk_229, s_row[18]);
            }
            float l_jk_230 = __shfl_sync(0xFFFFFFFF, l_ik_8, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_8, l_jk_230, s_row[19]);
            }
            float l_jk_231 = __shfl_sync(0xFFFFFFFF, l_ik_8, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_8, l_jk_231, s_row[20]);
            }
            float l_jk_232 = __shfl_sync(0xFFFFFFFF, l_ik_8, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_8, l_jk_232, s_row[21]);
            }
            float l_jk_233 = __shfl_sync(0xFFFFFFFF, l_ik_8, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_8, l_jk_233, s_row[22]);
            }
            float l_jk_234 = __shfl_sync(0xFFFFFFFF, l_ik_8, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_8, l_jk_234, s_row[23]);
            }
            float l_jk_235 = __shfl_sync(0xFFFFFFFF, l_ik_8, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_8, l_jk_235, s_row[24]);
            }
            float l_jk_236 = __shfl_sync(0xFFFFFFFF, l_ik_8, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_8, l_jk_236, s_row[25]);
            }
            float l_jk_237 = __shfl_sync(0xFFFFFFFF, l_ik_8, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_8, l_jk_237, s_row[26]);
            }
            float l_jk_238 = __shfl_sync(0xFFFFFFFF, l_ik_8, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_8, l_jk_238, s_row[27]);
            }
            float l_jk_239 = __shfl_sync(0xFFFFFFFF, l_ik_8, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_8, l_jk_239, s_row[28]);
            }
            float l_jk_240 = __shfl_sync(0xFFFFFFFF, l_ik_8, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_8, l_jk_240, s_row[29]);
            }
            float l_jk_241 = __shfl_sync(0xFFFFFFFF, l_ik_8, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_8, l_jk_241, s_row[30]);
            }
            float l_jk_242 = __shfl_sync(0xFFFFFFFF, l_ik_8, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_8, l_jk_242, s_row[31]);
            }
            float piv_9 = __shfl_sync(0xFFFFFFFF, s_row[9], 9);
            int valid_k_9 = ((piv_9 > 1e-14f && piv_9 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_241 = rsqrtf(piv_9);
            float inv_d_9 = ((valid_k_9 == 1) ? _rsqrt_241 : 0.0f);
            float l_ik_9 = ((lane >= 9 && lane < 32 && valid_k_9 == 1) ? s_row[9] * inv_d_9 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 9] = l_ik_9;
            }
            if (lane == 9) {
                red_smem[9] = inv_d_9;
            }
            float l_jk_243 = __shfl_sync(0xFFFFFFFF, l_ik_9, 10);
            if (lane >= 10 && lane < 32) {
                s_row[10] = __fmaf_rn(-l_ik_9, l_jk_243, s_row[10]);
            }
            float l_jk_244 = __shfl_sync(0xFFFFFFFF, l_ik_9, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_9, l_jk_244, s_row[11]);
            }
            float l_jk_245 = __shfl_sync(0xFFFFFFFF, l_ik_9, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_9, l_jk_245, s_row[12]);
            }
            float l_jk_246 = __shfl_sync(0xFFFFFFFF, l_ik_9, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_9, l_jk_246, s_row[13]);
            }
            float l_jk_247 = __shfl_sync(0xFFFFFFFF, l_ik_9, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_9, l_jk_247, s_row[14]);
            }
            float l_jk_248 = __shfl_sync(0xFFFFFFFF, l_ik_9, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_9, l_jk_248, s_row[15]);
            }
            float l_jk_249 = __shfl_sync(0xFFFFFFFF, l_ik_9, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_9, l_jk_249, s_row[16]);
            }
            float l_jk_250 = __shfl_sync(0xFFFFFFFF, l_ik_9, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_9, l_jk_250, s_row[17]);
            }
            float l_jk_251 = __shfl_sync(0xFFFFFFFF, l_ik_9, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_9, l_jk_251, s_row[18]);
            }
            float l_jk_252 = __shfl_sync(0xFFFFFFFF, l_ik_9, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_9, l_jk_252, s_row[19]);
            }
            float l_jk_253 = __shfl_sync(0xFFFFFFFF, l_ik_9, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_9, l_jk_253, s_row[20]);
            }
            float l_jk_254 = __shfl_sync(0xFFFFFFFF, l_ik_9, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_9, l_jk_254, s_row[21]);
            }
            float l_jk_255 = __shfl_sync(0xFFFFFFFF, l_ik_9, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_9, l_jk_255, s_row[22]);
            }
            float l_jk_256 = __shfl_sync(0xFFFFFFFF, l_ik_9, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_9, l_jk_256, s_row[23]);
            }
            float l_jk_257 = __shfl_sync(0xFFFFFFFF, l_ik_9, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_9, l_jk_257, s_row[24]);
            }
            float l_jk_258 = __shfl_sync(0xFFFFFFFF, l_ik_9, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_9, l_jk_258, s_row[25]);
            }
            float l_jk_259 = __shfl_sync(0xFFFFFFFF, l_ik_9, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_9, l_jk_259, s_row[26]);
            }
            float l_jk_260 = __shfl_sync(0xFFFFFFFF, l_ik_9, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_9, l_jk_260, s_row[27]);
            }
            float l_jk_261 = __shfl_sync(0xFFFFFFFF, l_ik_9, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_9, l_jk_261, s_row[28]);
            }
            float l_jk_262 = __shfl_sync(0xFFFFFFFF, l_ik_9, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_9, l_jk_262, s_row[29]);
            }
            float l_jk_263 = __shfl_sync(0xFFFFFFFF, l_ik_9, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_9, l_jk_263, s_row[30]);
            }
            float l_jk_264 = __shfl_sync(0xFFFFFFFF, l_ik_9, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_9, l_jk_264, s_row[31]);
            }
            float piv_10 = __shfl_sync(0xFFFFFFFF, s_row[10], 10);
            int valid_k_10 = ((piv_10 > 1e-14f && piv_10 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_242 = rsqrtf(piv_10);
            float inv_d_10 = ((valid_k_10 == 1) ? _rsqrt_242 : 0.0f);
            float l_ik_10 = ((lane >= 10 && lane < 32 && valid_k_10 == 1) ? s_row[10] * inv_d_10 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 10] = l_ik_10;
            }
            if (lane == 10) {
                red_smem[10] = inv_d_10;
            }
            float l_jk_265 = __shfl_sync(0xFFFFFFFF, l_ik_10, 11);
            if (lane >= 11 && lane < 32) {
                s_row[11] = __fmaf_rn(-l_ik_10, l_jk_265, s_row[11]);
            }
            float l_jk_266 = __shfl_sync(0xFFFFFFFF, l_ik_10, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_10, l_jk_266, s_row[12]);
            }
            float l_jk_267 = __shfl_sync(0xFFFFFFFF, l_ik_10, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_10, l_jk_267, s_row[13]);
            }
            float l_jk_268 = __shfl_sync(0xFFFFFFFF, l_ik_10, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_10, l_jk_268, s_row[14]);
            }
            float l_jk_269 = __shfl_sync(0xFFFFFFFF, l_ik_10, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_10, l_jk_269, s_row[15]);
            }
            float l_jk_270 = __shfl_sync(0xFFFFFFFF, l_ik_10, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_10, l_jk_270, s_row[16]);
            }
            float l_jk_271 = __shfl_sync(0xFFFFFFFF, l_ik_10, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_10, l_jk_271, s_row[17]);
            }
            float l_jk_272 = __shfl_sync(0xFFFFFFFF, l_ik_10, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_10, l_jk_272, s_row[18]);
            }
            float l_jk_273 = __shfl_sync(0xFFFFFFFF, l_ik_10, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_10, l_jk_273, s_row[19]);
            }
            float l_jk_274 = __shfl_sync(0xFFFFFFFF, l_ik_10, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_10, l_jk_274, s_row[20]);
            }
            float l_jk_275 = __shfl_sync(0xFFFFFFFF, l_ik_10, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_10, l_jk_275, s_row[21]);
            }
            float l_jk_276 = __shfl_sync(0xFFFFFFFF, l_ik_10, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_10, l_jk_276, s_row[22]);
            }
            float l_jk_277 = __shfl_sync(0xFFFFFFFF, l_ik_10, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_10, l_jk_277, s_row[23]);
            }
            float l_jk_278 = __shfl_sync(0xFFFFFFFF, l_ik_10, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_10, l_jk_278, s_row[24]);
            }
            float l_jk_279 = __shfl_sync(0xFFFFFFFF, l_ik_10, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_10, l_jk_279, s_row[25]);
            }
            float l_jk_280 = __shfl_sync(0xFFFFFFFF, l_ik_10, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_10, l_jk_280, s_row[26]);
            }
            float l_jk_281 = __shfl_sync(0xFFFFFFFF, l_ik_10, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_10, l_jk_281, s_row[27]);
            }
            float l_jk_282 = __shfl_sync(0xFFFFFFFF, l_ik_10, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_10, l_jk_282, s_row[28]);
            }
            float l_jk_283 = __shfl_sync(0xFFFFFFFF, l_ik_10, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_10, l_jk_283, s_row[29]);
            }
            float l_jk_284 = __shfl_sync(0xFFFFFFFF, l_ik_10, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_10, l_jk_284, s_row[30]);
            }
            float l_jk_285 = __shfl_sync(0xFFFFFFFF, l_ik_10, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_10, l_jk_285, s_row[31]);
            }
            float piv_11 = __shfl_sync(0xFFFFFFFF, s_row[11], 11);
            int valid_k_11 = ((piv_11 > 1e-14f && piv_11 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_243 = rsqrtf(piv_11);
            float inv_d_11 = ((valid_k_11 == 1) ? _rsqrt_243 : 0.0f);
            float l_ik_11 = ((lane >= 11 && lane < 32 && valid_k_11 == 1) ? s_row[11] * inv_d_11 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 11] = l_ik_11;
            }
            if (lane == 11) {
                red_smem[11] = inv_d_11;
            }
            float l_jk_286 = __shfl_sync(0xFFFFFFFF, l_ik_11, 12);
            if (lane >= 12 && lane < 32) {
                s_row[12] = __fmaf_rn(-l_ik_11, l_jk_286, s_row[12]);
            }
            float l_jk_287 = __shfl_sync(0xFFFFFFFF, l_ik_11, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_11, l_jk_287, s_row[13]);
            }
            float l_jk_288 = __shfl_sync(0xFFFFFFFF, l_ik_11, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_11, l_jk_288, s_row[14]);
            }
            float l_jk_289 = __shfl_sync(0xFFFFFFFF, l_ik_11, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_11, l_jk_289, s_row[15]);
            }
            float l_jk_290 = __shfl_sync(0xFFFFFFFF, l_ik_11, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_11, l_jk_290, s_row[16]);
            }
            float l_jk_291 = __shfl_sync(0xFFFFFFFF, l_ik_11, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_11, l_jk_291, s_row[17]);
            }
            float l_jk_292 = __shfl_sync(0xFFFFFFFF, l_ik_11, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_11, l_jk_292, s_row[18]);
            }
            float l_jk_293 = __shfl_sync(0xFFFFFFFF, l_ik_11, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_11, l_jk_293, s_row[19]);
            }
            float l_jk_294 = __shfl_sync(0xFFFFFFFF, l_ik_11, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_11, l_jk_294, s_row[20]);
            }
            float l_jk_295 = __shfl_sync(0xFFFFFFFF, l_ik_11, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_11, l_jk_295, s_row[21]);
            }
            float l_jk_296 = __shfl_sync(0xFFFFFFFF, l_ik_11, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_11, l_jk_296, s_row[22]);
            }
            float l_jk_297 = __shfl_sync(0xFFFFFFFF, l_ik_11, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_11, l_jk_297, s_row[23]);
            }
            float l_jk_298 = __shfl_sync(0xFFFFFFFF, l_ik_11, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_11, l_jk_298, s_row[24]);
            }
            float l_jk_299 = __shfl_sync(0xFFFFFFFF, l_ik_11, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_11, l_jk_299, s_row[25]);
            }
            float l_jk_300 = __shfl_sync(0xFFFFFFFF, l_ik_11, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_11, l_jk_300, s_row[26]);
            }
            float l_jk_301 = __shfl_sync(0xFFFFFFFF, l_ik_11, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_11, l_jk_301, s_row[27]);
            }
            float l_jk_302 = __shfl_sync(0xFFFFFFFF, l_ik_11, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_11, l_jk_302, s_row[28]);
            }
            float l_jk_303 = __shfl_sync(0xFFFFFFFF, l_ik_11, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_11, l_jk_303, s_row[29]);
            }
            float l_jk_304 = __shfl_sync(0xFFFFFFFF, l_ik_11, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_11, l_jk_304, s_row[30]);
            }
            float l_jk_305 = __shfl_sync(0xFFFFFFFF, l_ik_11, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_11, l_jk_305, s_row[31]);
            }
            float piv_12 = __shfl_sync(0xFFFFFFFF, s_row[12], 12);
            int valid_k_12 = ((piv_12 > 1e-14f && piv_12 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_244 = rsqrtf(piv_12);
            float inv_d_12 = ((valid_k_12 == 1) ? _rsqrt_244 : 0.0f);
            float l_ik_12 = ((lane >= 12 && lane < 32 && valid_k_12 == 1) ? s_row[12] * inv_d_12 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 12] = l_ik_12;
            }
            if (lane == 12) {
                red_smem[12] = inv_d_12;
            }
            float l_jk_306 = __shfl_sync(0xFFFFFFFF, l_ik_12, 13);
            if (lane >= 13 && lane < 32) {
                s_row[13] = __fmaf_rn(-l_ik_12, l_jk_306, s_row[13]);
            }
            float l_jk_307 = __shfl_sync(0xFFFFFFFF, l_ik_12, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_12, l_jk_307, s_row[14]);
            }
            float l_jk_308 = __shfl_sync(0xFFFFFFFF, l_ik_12, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_12, l_jk_308, s_row[15]);
            }
            float l_jk_309 = __shfl_sync(0xFFFFFFFF, l_ik_12, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_12, l_jk_309, s_row[16]);
            }
            float l_jk_310 = __shfl_sync(0xFFFFFFFF, l_ik_12, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_12, l_jk_310, s_row[17]);
            }
            float l_jk_311 = __shfl_sync(0xFFFFFFFF, l_ik_12, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_12, l_jk_311, s_row[18]);
            }
            float l_jk_312 = __shfl_sync(0xFFFFFFFF, l_ik_12, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_12, l_jk_312, s_row[19]);
            }
            float l_jk_313 = __shfl_sync(0xFFFFFFFF, l_ik_12, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_12, l_jk_313, s_row[20]);
            }
            float l_jk_314 = __shfl_sync(0xFFFFFFFF, l_ik_12, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_12, l_jk_314, s_row[21]);
            }
            float l_jk_315 = __shfl_sync(0xFFFFFFFF, l_ik_12, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_12, l_jk_315, s_row[22]);
            }
            float l_jk_316 = __shfl_sync(0xFFFFFFFF, l_ik_12, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_12, l_jk_316, s_row[23]);
            }
            float l_jk_317 = __shfl_sync(0xFFFFFFFF, l_ik_12, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_12, l_jk_317, s_row[24]);
            }
            float l_jk_318 = __shfl_sync(0xFFFFFFFF, l_ik_12, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_12, l_jk_318, s_row[25]);
            }
            float l_jk_319 = __shfl_sync(0xFFFFFFFF, l_ik_12, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_12, l_jk_319, s_row[26]);
            }
            float l_jk_320 = __shfl_sync(0xFFFFFFFF, l_ik_12, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_12, l_jk_320, s_row[27]);
            }
            float l_jk_321 = __shfl_sync(0xFFFFFFFF, l_ik_12, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_12, l_jk_321, s_row[28]);
            }
            float l_jk_322 = __shfl_sync(0xFFFFFFFF, l_ik_12, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_12, l_jk_322, s_row[29]);
            }
            float l_jk_323 = __shfl_sync(0xFFFFFFFF, l_ik_12, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_12, l_jk_323, s_row[30]);
            }
            float l_jk_324 = __shfl_sync(0xFFFFFFFF, l_ik_12, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_12, l_jk_324, s_row[31]);
            }
            float piv_13 = __shfl_sync(0xFFFFFFFF, s_row[13], 13);
            int valid_k_13 = ((piv_13 > 1e-14f && piv_13 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_245 = rsqrtf(piv_13);
            float inv_d_13 = ((valid_k_13 == 1) ? _rsqrt_245 : 0.0f);
            float l_ik_13 = ((lane >= 13 && lane < 32 && valid_k_13 == 1) ? s_row[13] * inv_d_13 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 13] = l_ik_13;
            }
            if (lane == 13) {
                red_smem[13] = inv_d_13;
            }
            float l_jk_325 = __shfl_sync(0xFFFFFFFF, l_ik_13, 14);
            if (lane >= 14 && lane < 32) {
                s_row[14] = __fmaf_rn(-l_ik_13, l_jk_325, s_row[14]);
            }
            float l_jk_326 = __shfl_sync(0xFFFFFFFF, l_ik_13, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_13, l_jk_326, s_row[15]);
            }
            float l_jk_327 = __shfl_sync(0xFFFFFFFF, l_ik_13, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_13, l_jk_327, s_row[16]);
            }
            float l_jk_328 = __shfl_sync(0xFFFFFFFF, l_ik_13, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_13, l_jk_328, s_row[17]);
            }
            float l_jk_329 = __shfl_sync(0xFFFFFFFF, l_ik_13, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_13, l_jk_329, s_row[18]);
            }
            float l_jk_330 = __shfl_sync(0xFFFFFFFF, l_ik_13, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_13, l_jk_330, s_row[19]);
            }
            float l_jk_331 = __shfl_sync(0xFFFFFFFF, l_ik_13, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_13, l_jk_331, s_row[20]);
            }
            float l_jk_332 = __shfl_sync(0xFFFFFFFF, l_ik_13, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_13, l_jk_332, s_row[21]);
            }
            float l_jk_333 = __shfl_sync(0xFFFFFFFF, l_ik_13, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_13, l_jk_333, s_row[22]);
            }
            float l_jk_334 = __shfl_sync(0xFFFFFFFF, l_ik_13, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_13, l_jk_334, s_row[23]);
            }
            float l_jk_335 = __shfl_sync(0xFFFFFFFF, l_ik_13, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_13, l_jk_335, s_row[24]);
            }
            float l_jk_336 = __shfl_sync(0xFFFFFFFF, l_ik_13, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_13, l_jk_336, s_row[25]);
            }
            float l_jk_337 = __shfl_sync(0xFFFFFFFF, l_ik_13, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_13, l_jk_337, s_row[26]);
            }
            float l_jk_338 = __shfl_sync(0xFFFFFFFF, l_ik_13, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_13, l_jk_338, s_row[27]);
            }
            float l_jk_339 = __shfl_sync(0xFFFFFFFF, l_ik_13, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_13, l_jk_339, s_row[28]);
            }
            float l_jk_340 = __shfl_sync(0xFFFFFFFF, l_ik_13, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_13, l_jk_340, s_row[29]);
            }
            float l_jk_341 = __shfl_sync(0xFFFFFFFF, l_ik_13, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_13, l_jk_341, s_row[30]);
            }
            float l_jk_342 = __shfl_sync(0xFFFFFFFF, l_ik_13, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_13, l_jk_342, s_row[31]);
            }
            float piv_14 = __shfl_sync(0xFFFFFFFF, s_row[14], 14);
            int valid_k_14 = ((piv_14 > 1e-14f && piv_14 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_246 = rsqrtf(piv_14);
            float inv_d_14 = ((valid_k_14 == 1) ? _rsqrt_246 : 0.0f);
            float l_ik_14 = ((lane >= 14 && lane < 32 && valid_k_14 == 1) ? s_row[14] * inv_d_14 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 14] = l_ik_14;
            }
            if (lane == 14) {
                red_smem[14] = inv_d_14;
            }
            float l_jk_343 = __shfl_sync(0xFFFFFFFF, l_ik_14, 15);
            if (lane >= 15 && lane < 32) {
                s_row[15] = __fmaf_rn(-l_ik_14, l_jk_343, s_row[15]);
            }
            float l_jk_344 = __shfl_sync(0xFFFFFFFF, l_ik_14, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_14, l_jk_344, s_row[16]);
            }
            float l_jk_345 = __shfl_sync(0xFFFFFFFF, l_ik_14, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_14, l_jk_345, s_row[17]);
            }
            float l_jk_346 = __shfl_sync(0xFFFFFFFF, l_ik_14, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_14, l_jk_346, s_row[18]);
            }
            float l_jk_347 = __shfl_sync(0xFFFFFFFF, l_ik_14, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_14, l_jk_347, s_row[19]);
            }
            float l_jk_348 = __shfl_sync(0xFFFFFFFF, l_ik_14, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_14, l_jk_348, s_row[20]);
            }
            float l_jk_349 = __shfl_sync(0xFFFFFFFF, l_ik_14, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_14, l_jk_349, s_row[21]);
            }
            float l_jk_350 = __shfl_sync(0xFFFFFFFF, l_ik_14, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_14, l_jk_350, s_row[22]);
            }
            float l_jk_351 = __shfl_sync(0xFFFFFFFF, l_ik_14, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_14, l_jk_351, s_row[23]);
            }
            float l_jk_352 = __shfl_sync(0xFFFFFFFF, l_ik_14, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_14, l_jk_352, s_row[24]);
            }
            float l_jk_353 = __shfl_sync(0xFFFFFFFF, l_ik_14, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_14, l_jk_353, s_row[25]);
            }
            float l_jk_354 = __shfl_sync(0xFFFFFFFF, l_ik_14, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_14, l_jk_354, s_row[26]);
            }
            float l_jk_355 = __shfl_sync(0xFFFFFFFF, l_ik_14, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_14, l_jk_355, s_row[27]);
            }
            float l_jk_356 = __shfl_sync(0xFFFFFFFF, l_ik_14, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_14, l_jk_356, s_row[28]);
            }
            float l_jk_357 = __shfl_sync(0xFFFFFFFF, l_ik_14, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_14, l_jk_357, s_row[29]);
            }
            float l_jk_358 = __shfl_sync(0xFFFFFFFF, l_ik_14, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_14, l_jk_358, s_row[30]);
            }
            float l_jk_359 = __shfl_sync(0xFFFFFFFF, l_ik_14, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_14, l_jk_359, s_row[31]);
            }
            float piv_15 = __shfl_sync(0xFFFFFFFF, s_row[15], 15);
            int valid_k_15 = ((piv_15 > 1e-14f && piv_15 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_247 = rsqrtf(piv_15);
            float inv_d_15 = ((valid_k_15 == 1) ? _rsqrt_247 : 0.0f);
            float l_ik_15 = ((lane >= 15 && lane < 32 && valid_k_15 == 1) ? s_row[15] * inv_d_15 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 15] = l_ik_15;
            }
            if (lane == 15) {
                red_smem[15] = inv_d_15;
            }
            float l_jk_360 = __shfl_sync(0xFFFFFFFF, l_ik_15, 16);
            if (lane >= 16 && lane < 32) {
                s_row[16] = __fmaf_rn(-l_ik_15, l_jk_360, s_row[16]);
            }
            float l_jk_361 = __shfl_sync(0xFFFFFFFF, l_ik_15, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_15, l_jk_361, s_row[17]);
            }
            float l_jk_362 = __shfl_sync(0xFFFFFFFF, l_ik_15, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_15, l_jk_362, s_row[18]);
            }
            float l_jk_363 = __shfl_sync(0xFFFFFFFF, l_ik_15, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_15, l_jk_363, s_row[19]);
            }
            float l_jk_364 = __shfl_sync(0xFFFFFFFF, l_ik_15, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_15, l_jk_364, s_row[20]);
            }
            float l_jk_365 = __shfl_sync(0xFFFFFFFF, l_ik_15, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_15, l_jk_365, s_row[21]);
            }
            float l_jk_366 = __shfl_sync(0xFFFFFFFF, l_ik_15, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_15, l_jk_366, s_row[22]);
            }
            float l_jk_367 = __shfl_sync(0xFFFFFFFF, l_ik_15, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_15, l_jk_367, s_row[23]);
            }
            float l_jk_368 = __shfl_sync(0xFFFFFFFF, l_ik_15, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_15, l_jk_368, s_row[24]);
            }
            float l_jk_369 = __shfl_sync(0xFFFFFFFF, l_ik_15, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_15, l_jk_369, s_row[25]);
            }
            float l_jk_370 = __shfl_sync(0xFFFFFFFF, l_ik_15, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_15, l_jk_370, s_row[26]);
            }
            float l_jk_371 = __shfl_sync(0xFFFFFFFF, l_ik_15, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_15, l_jk_371, s_row[27]);
            }
            float l_jk_372 = __shfl_sync(0xFFFFFFFF, l_ik_15, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_15, l_jk_372, s_row[28]);
            }
            float l_jk_373 = __shfl_sync(0xFFFFFFFF, l_ik_15, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_15, l_jk_373, s_row[29]);
            }
            float l_jk_374 = __shfl_sync(0xFFFFFFFF, l_ik_15, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_15, l_jk_374, s_row[30]);
            }
            float l_jk_375 = __shfl_sync(0xFFFFFFFF, l_ik_15, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_15, l_jk_375, s_row[31]);
            }
            float piv_16 = __shfl_sync(0xFFFFFFFF, s_row[16], 16);
            int valid_k_16 = ((piv_16 > 1e-14f && piv_16 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_248 = rsqrtf(piv_16);
            float inv_d_16 = ((valid_k_16 == 1) ? _rsqrt_248 : 0.0f);
            float l_ik_16 = ((lane >= 16 && lane < 32 && valid_k_16 == 1) ? s_row[16] * inv_d_16 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 16] = l_ik_16;
            }
            if (lane == 16) {
                red_smem[16] = inv_d_16;
            }
            float l_jk_376 = __shfl_sync(0xFFFFFFFF, l_ik_16, 17);
            if (lane >= 17 && lane < 32) {
                s_row[17] = __fmaf_rn(-l_ik_16, l_jk_376, s_row[17]);
            }
            float l_jk_377 = __shfl_sync(0xFFFFFFFF, l_ik_16, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_16, l_jk_377, s_row[18]);
            }
            float l_jk_378 = __shfl_sync(0xFFFFFFFF, l_ik_16, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_16, l_jk_378, s_row[19]);
            }
            float l_jk_379 = __shfl_sync(0xFFFFFFFF, l_ik_16, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_16, l_jk_379, s_row[20]);
            }
            float l_jk_380 = __shfl_sync(0xFFFFFFFF, l_ik_16, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_16, l_jk_380, s_row[21]);
            }
            float l_jk_381 = __shfl_sync(0xFFFFFFFF, l_ik_16, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_16, l_jk_381, s_row[22]);
            }
            float l_jk_382 = __shfl_sync(0xFFFFFFFF, l_ik_16, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_16, l_jk_382, s_row[23]);
            }
            float l_jk_383 = __shfl_sync(0xFFFFFFFF, l_ik_16, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_16, l_jk_383, s_row[24]);
            }
            float l_jk_384 = __shfl_sync(0xFFFFFFFF, l_ik_16, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_16, l_jk_384, s_row[25]);
            }
            float l_jk_385 = __shfl_sync(0xFFFFFFFF, l_ik_16, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_16, l_jk_385, s_row[26]);
            }
            float l_jk_386 = __shfl_sync(0xFFFFFFFF, l_ik_16, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_16, l_jk_386, s_row[27]);
            }
            float l_jk_387 = __shfl_sync(0xFFFFFFFF, l_ik_16, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_16, l_jk_387, s_row[28]);
            }
            float l_jk_388 = __shfl_sync(0xFFFFFFFF, l_ik_16, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_16, l_jk_388, s_row[29]);
            }
            float l_jk_389 = __shfl_sync(0xFFFFFFFF, l_ik_16, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_16, l_jk_389, s_row[30]);
            }
            float l_jk_390 = __shfl_sync(0xFFFFFFFF, l_ik_16, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_16, l_jk_390, s_row[31]);
            }
            float piv_17 = __shfl_sync(0xFFFFFFFF, s_row[17], 17);
            int valid_k_17 = ((piv_17 > 1e-14f && piv_17 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_249 = rsqrtf(piv_17);
            float inv_d_17 = ((valid_k_17 == 1) ? _rsqrt_249 : 0.0f);
            float l_ik_17 = ((lane >= 17 && lane < 32 && valid_k_17 == 1) ? s_row[17] * inv_d_17 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 17] = l_ik_17;
            }
            if (lane == 17) {
                red_smem[17] = inv_d_17;
            }
            float l_jk_391 = __shfl_sync(0xFFFFFFFF, l_ik_17, 18);
            if (lane >= 18 && lane < 32) {
                s_row[18] = __fmaf_rn(-l_ik_17, l_jk_391, s_row[18]);
            }
            float l_jk_392 = __shfl_sync(0xFFFFFFFF, l_ik_17, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_17, l_jk_392, s_row[19]);
            }
            float l_jk_393 = __shfl_sync(0xFFFFFFFF, l_ik_17, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_17, l_jk_393, s_row[20]);
            }
            float l_jk_394 = __shfl_sync(0xFFFFFFFF, l_ik_17, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_17, l_jk_394, s_row[21]);
            }
            float l_jk_395 = __shfl_sync(0xFFFFFFFF, l_ik_17, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_17, l_jk_395, s_row[22]);
            }
            float l_jk_396 = __shfl_sync(0xFFFFFFFF, l_ik_17, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_17, l_jk_396, s_row[23]);
            }
            float l_jk_397 = __shfl_sync(0xFFFFFFFF, l_ik_17, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_17, l_jk_397, s_row[24]);
            }
            float l_jk_398 = __shfl_sync(0xFFFFFFFF, l_ik_17, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_17, l_jk_398, s_row[25]);
            }
            float l_jk_399 = __shfl_sync(0xFFFFFFFF, l_ik_17, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_17, l_jk_399, s_row[26]);
            }
            float l_jk_400 = __shfl_sync(0xFFFFFFFF, l_ik_17, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_17, l_jk_400, s_row[27]);
            }
            float l_jk_401 = __shfl_sync(0xFFFFFFFF, l_ik_17, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_17, l_jk_401, s_row[28]);
            }
            float l_jk_402 = __shfl_sync(0xFFFFFFFF, l_ik_17, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_17, l_jk_402, s_row[29]);
            }
            float l_jk_403 = __shfl_sync(0xFFFFFFFF, l_ik_17, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_17, l_jk_403, s_row[30]);
            }
            float l_jk_404 = __shfl_sync(0xFFFFFFFF, l_ik_17, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_17, l_jk_404, s_row[31]);
            }
            float piv_18 = __shfl_sync(0xFFFFFFFF, s_row[18], 18);
            int valid_k_18 = ((piv_18 > 1e-14f && piv_18 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_250 = rsqrtf(piv_18);
            float inv_d_18 = ((valid_k_18 == 1) ? _rsqrt_250 : 0.0f);
            float l_ik_18 = ((lane >= 18 && lane < 32 && valid_k_18 == 1) ? s_row[18] * inv_d_18 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 18] = l_ik_18;
            }
            if (lane == 18) {
                red_smem[18] = inv_d_18;
            }
            float l_jk_405 = __shfl_sync(0xFFFFFFFF, l_ik_18, 19);
            if (lane >= 19 && lane < 32) {
                s_row[19] = __fmaf_rn(-l_ik_18, l_jk_405, s_row[19]);
            }
            float l_jk_406 = __shfl_sync(0xFFFFFFFF, l_ik_18, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_18, l_jk_406, s_row[20]);
            }
            float l_jk_407 = __shfl_sync(0xFFFFFFFF, l_ik_18, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_18, l_jk_407, s_row[21]);
            }
            float l_jk_408 = __shfl_sync(0xFFFFFFFF, l_ik_18, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_18, l_jk_408, s_row[22]);
            }
            float l_jk_409 = __shfl_sync(0xFFFFFFFF, l_ik_18, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_18, l_jk_409, s_row[23]);
            }
            float l_jk_410 = __shfl_sync(0xFFFFFFFF, l_ik_18, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_18, l_jk_410, s_row[24]);
            }
            float l_jk_411 = __shfl_sync(0xFFFFFFFF, l_ik_18, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_18, l_jk_411, s_row[25]);
            }
            float l_jk_412 = __shfl_sync(0xFFFFFFFF, l_ik_18, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_18, l_jk_412, s_row[26]);
            }
            float l_jk_413 = __shfl_sync(0xFFFFFFFF, l_ik_18, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_18, l_jk_413, s_row[27]);
            }
            float l_jk_414 = __shfl_sync(0xFFFFFFFF, l_ik_18, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_18, l_jk_414, s_row[28]);
            }
            float l_jk_415 = __shfl_sync(0xFFFFFFFF, l_ik_18, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_18, l_jk_415, s_row[29]);
            }
            float l_jk_416 = __shfl_sync(0xFFFFFFFF, l_ik_18, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_18, l_jk_416, s_row[30]);
            }
            float l_jk_417 = __shfl_sync(0xFFFFFFFF, l_ik_18, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_18, l_jk_417, s_row[31]);
            }
            float piv_19 = __shfl_sync(0xFFFFFFFF, s_row[19], 19);
            int valid_k_19 = ((piv_19 > 1e-14f && piv_19 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_251 = rsqrtf(piv_19);
            float inv_d_19 = ((valid_k_19 == 1) ? _rsqrt_251 : 0.0f);
            float l_ik_19 = ((lane >= 19 && lane < 32 && valid_k_19 == 1) ? s_row[19] * inv_d_19 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 19] = l_ik_19;
            }
            if (lane == 19) {
                red_smem[19] = inv_d_19;
            }
            float l_jk_418 = __shfl_sync(0xFFFFFFFF, l_ik_19, 20);
            if (lane >= 20 && lane < 32) {
                s_row[20] = __fmaf_rn(-l_ik_19, l_jk_418, s_row[20]);
            }
            float l_jk_419 = __shfl_sync(0xFFFFFFFF, l_ik_19, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_19, l_jk_419, s_row[21]);
            }
            float l_jk_420 = __shfl_sync(0xFFFFFFFF, l_ik_19, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_19, l_jk_420, s_row[22]);
            }
            float l_jk_421 = __shfl_sync(0xFFFFFFFF, l_ik_19, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_19, l_jk_421, s_row[23]);
            }
            float l_jk_422 = __shfl_sync(0xFFFFFFFF, l_ik_19, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_19, l_jk_422, s_row[24]);
            }
            float l_jk_423 = __shfl_sync(0xFFFFFFFF, l_ik_19, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_19, l_jk_423, s_row[25]);
            }
            float l_jk_424 = __shfl_sync(0xFFFFFFFF, l_ik_19, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_19, l_jk_424, s_row[26]);
            }
            float l_jk_425 = __shfl_sync(0xFFFFFFFF, l_ik_19, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_19, l_jk_425, s_row[27]);
            }
            float l_jk_426 = __shfl_sync(0xFFFFFFFF, l_ik_19, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_19, l_jk_426, s_row[28]);
            }
            float l_jk_427 = __shfl_sync(0xFFFFFFFF, l_ik_19, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_19, l_jk_427, s_row[29]);
            }
            float l_jk_428 = __shfl_sync(0xFFFFFFFF, l_ik_19, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_19, l_jk_428, s_row[30]);
            }
            float l_jk_429 = __shfl_sync(0xFFFFFFFF, l_ik_19, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_19, l_jk_429, s_row[31]);
            }
            float piv_20 = __shfl_sync(0xFFFFFFFF, s_row[20], 20);
            int valid_k_20 = ((piv_20 > 1e-14f && piv_20 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_252 = rsqrtf(piv_20);
            float inv_d_20 = ((valid_k_20 == 1) ? _rsqrt_252 : 0.0f);
            float l_ik_20 = ((lane >= 20 && lane < 32 && valid_k_20 == 1) ? s_row[20] * inv_d_20 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 20] = l_ik_20;
            }
            if (lane == 20) {
                red_smem[20] = inv_d_20;
            }
            float l_jk_430 = __shfl_sync(0xFFFFFFFF, l_ik_20, 21);
            if (lane >= 21 && lane < 32) {
                s_row[21] = __fmaf_rn(-l_ik_20, l_jk_430, s_row[21]);
            }
            float l_jk_431 = __shfl_sync(0xFFFFFFFF, l_ik_20, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_20, l_jk_431, s_row[22]);
            }
            float l_jk_432 = __shfl_sync(0xFFFFFFFF, l_ik_20, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_20, l_jk_432, s_row[23]);
            }
            float l_jk_433 = __shfl_sync(0xFFFFFFFF, l_ik_20, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_20, l_jk_433, s_row[24]);
            }
            float l_jk_434 = __shfl_sync(0xFFFFFFFF, l_ik_20, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_20, l_jk_434, s_row[25]);
            }
            float l_jk_435 = __shfl_sync(0xFFFFFFFF, l_ik_20, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_20, l_jk_435, s_row[26]);
            }
            float l_jk_436 = __shfl_sync(0xFFFFFFFF, l_ik_20, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_20, l_jk_436, s_row[27]);
            }
            float l_jk_437 = __shfl_sync(0xFFFFFFFF, l_ik_20, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_20, l_jk_437, s_row[28]);
            }
            float l_jk_438 = __shfl_sync(0xFFFFFFFF, l_ik_20, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_20, l_jk_438, s_row[29]);
            }
            float l_jk_439 = __shfl_sync(0xFFFFFFFF, l_ik_20, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_20, l_jk_439, s_row[30]);
            }
            float l_jk_440 = __shfl_sync(0xFFFFFFFF, l_ik_20, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_20, l_jk_440, s_row[31]);
            }
            float piv_21 = __shfl_sync(0xFFFFFFFF, s_row[21], 21);
            int valid_k_21 = ((piv_21 > 1e-14f && piv_21 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_253 = rsqrtf(piv_21);
            float inv_d_21 = ((valid_k_21 == 1) ? _rsqrt_253 : 0.0f);
            float l_ik_21 = ((lane >= 21 && lane < 32 && valid_k_21 == 1) ? s_row[21] * inv_d_21 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 21] = l_ik_21;
            }
            if (lane == 21) {
                red_smem[21] = inv_d_21;
            }
            float l_jk_441 = __shfl_sync(0xFFFFFFFF, l_ik_21, 22);
            if (lane >= 22 && lane < 32) {
                s_row[22] = __fmaf_rn(-l_ik_21, l_jk_441, s_row[22]);
            }
            float l_jk_442 = __shfl_sync(0xFFFFFFFF, l_ik_21, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_21, l_jk_442, s_row[23]);
            }
            float l_jk_443 = __shfl_sync(0xFFFFFFFF, l_ik_21, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_21, l_jk_443, s_row[24]);
            }
            float l_jk_444 = __shfl_sync(0xFFFFFFFF, l_ik_21, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_21, l_jk_444, s_row[25]);
            }
            float l_jk_445 = __shfl_sync(0xFFFFFFFF, l_ik_21, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_21, l_jk_445, s_row[26]);
            }
            float l_jk_446 = __shfl_sync(0xFFFFFFFF, l_ik_21, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_21, l_jk_446, s_row[27]);
            }
            float l_jk_447 = __shfl_sync(0xFFFFFFFF, l_ik_21, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_21, l_jk_447, s_row[28]);
            }
            float l_jk_448 = __shfl_sync(0xFFFFFFFF, l_ik_21, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_21, l_jk_448, s_row[29]);
            }
            float l_jk_449 = __shfl_sync(0xFFFFFFFF, l_ik_21, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_21, l_jk_449, s_row[30]);
            }
            float l_jk_450 = __shfl_sync(0xFFFFFFFF, l_ik_21, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_21, l_jk_450, s_row[31]);
            }
            float piv_22 = __shfl_sync(0xFFFFFFFF, s_row[22], 22);
            int valid_k_22 = ((piv_22 > 1e-14f && piv_22 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_254 = rsqrtf(piv_22);
            float inv_d_22 = ((valid_k_22 == 1) ? _rsqrt_254 : 0.0f);
            float l_ik_22 = ((lane >= 22 && lane < 32 && valid_k_22 == 1) ? s_row[22] * inv_d_22 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 22] = l_ik_22;
            }
            if (lane == 22) {
                red_smem[22] = inv_d_22;
            }
            float l_jk_451 = __shfl_sync(0xFFFFFFFF, l_ik_22, 23);
            if (lane >= 23 && lane < 32) {
                s_row[23] = __fmaf_rn(-l_ik_22, l_jk_451, s_row[23]);
            }
            float l_jk_452 = __shfl_sync(0xFFFFFFFF, l_ik_22, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_22, l_jk_452, s_row[24]);
            }
            float l_jk_453 = __shfl_sync(0xFFFFFFFF, l_ik_22, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_22, l_jk_453, s_row[25]);
            }
            float l_jk_454 = __shfl_sync(0xFFFFFFFF, l_ik_22, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_22, l_jk_454, s_row[26]);
            }
            float l_jk_455 = __shfl_sync(0xFFFFFFFF, l_ik_22, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_22, l_jk_455, s_row[27]);
            }
            float l_jk_456 = __shfl_sync(0xFFFFFFFF, l_ik_22, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_22, l_jk_456, s_row[28]);
            }
            float l_jk_457 = __shfl_sync(0xFFFFFFFF, l_ik_22, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_22, l_jk_457, s_row[29]);
            }
            float l_jk_458 = __shfl_sync(0xFFFFFFFF, l_ik_22, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_22, l_jk_458, s_row[30]);
            }
            float l_jk_459 = __shfl_sync(0xFFFFFFFF, l_ik_22, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_22, l_jk_459, s_row[31]);
            }
            float piv_23 = __shfl_sync(0xFFFFFFFF, s_row[23], 23);
            int valid_k_23 = ((piv_23 > 1e-14f && piv_23 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_255 = rsqrtf(piv_23);
            float inv_d_23 = ((valid_k_23 == 1) ? _rsqrt_255 : 0.0f);
            float l_ik_23 = ((lane >= 23 && lane < 32 && valid_k_23 == 1) ? s_row[23] * inv_d_23 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 23] = l_ik_23;
            }
            if (lane == 23) {
                red_smem[23] = inv_d_23;
            }
            float l_jk_460 = __shfl_sync(0xFFFFFFFF, l_ik_23, 24);
            if (lane >= 24 && lane < 32) {
                s_row[24] = __fmaf_rn(-l_ik_23, l_jk_460, s_row[24]);
            }
            float l_jk_461 = __shfl_sync(0xFFFFFFFF, l_ik_23, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_23, l_jk_461, s_row[25]);
            }
            float l_jk_462 = __shfl_sync(0xFFFFFFFF, l_ik_23, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_23, l_jk_462, s_row[26]);
            }
            float l_jk_463 = __shfl_sync(0xFFFFFFFF, l_ik_23, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_23, l_jk_463, s_row[27]);
            }
            float l_jk_464 = __shfl_sync(0xFFFFFFFF, l_ik_23, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_23, l_jk_464, s_row[28]);
            }
            float l_jk_465 = __shfl_sync(0xFFFFFFFF, l_ik_23, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_23, l_jk_465, s_row[29]);
            }
            float l_jk_466 = __shfl_sync(0xFFFFFFFF, l_ik_23, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_23, l_jk_466, s_row[30]);
            }
            float l_jk_467 = __shfl_sync(0xFFFFFFFF, l_ik_23, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_23, l_jk_467, s_row[31]);
            }
            float piv_24 = __shfl_sync(0xFFFFFFFF, s_row[24], 24);
            int valid_k_24 = ((piv_24 > 1e-14f && piv_24 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_256 = rsqrtf(piv_24);
            float inv_d_24 = ((valid_k_24 == 1) ? _rsqrt_256 : 0.0f);
            float l_ik_24 = ((lane >= 24 && lane < 32 && valid_k_24 == 1) ? s_row[24] * inv_d_24 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 24] = l_ik_24;
            }
            if (lane == 24) {
                red_smem[24] = inv_d_24;
            }
            float l_jk_468 = __shfl_sync(0xFFFFFFFF, l_ik_24, 25);
            if (lane >= 25 && lane < 32) {
                s_row[25] = __fmaf_rn(-l_ik_24, l_jk_468, s_row[25]);
            }
            float l_jk_469 = __shfl_sync(0xFFFFFFFF, l_ik_24, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_24, l_jk_469, s_row[26]);
            }
            float l_jk_470 = __shfl_sync(0xFFFFFFFF, l_ik_24, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_24, l_jk_470, s_row[27]);
            }
            float l_jk_471 = __shfl_sync(0xFFFFFFFF, l_ik_24, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_24, l_jk_471, s_row[28]);
            }
            float l_jk_472 = __shfl_sync(0xFFFFFFFF, l_ik_24, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_24, l_jk_472, s_row[29]);
            }
            float l_jk_473 = __shfl_sync(0xFFFFFFFF, l_ik_24, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_24, l_jk_473, s_row[30]);
            }
            float l_jk_474 = __shfl_sync(0xFFFFFFFF, l_ik_24, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_24, l_jk_474, s_row[31]);
            }
            float piv_25 = __shfl_sync(0xFFFFFFFF, s_row[25], 25);
            int valid_k_25 = ((piv_25 > 1e-14f && piv_25 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_257 = rsqrtf(piv_25);
            float inv_d_25 = ((valid_k_25 == 1) ? _rsqrt_257 : 0.0f);
            float l_ik_25 = ((lane >= 25 && lane < 32 && valid_k_25 == 1) ? s_row[25] * inv_d_25 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 25] = l_ik_25;
            }
            if (lane == 25) {
                red_smem[25] = inv_d_25;
            }
            float l_jk_475 = __shfl_sync(0xFFFFFFFF, l_ik_25, 26);
            if (lane >= 26 && lane < 32) {
                s_row[26] = __fmaf_rn(-l_ik_25, l_jk_475, s_row[26]);
            }
            float l_jk_476 = __shfl_sync(0xFFFFFFFF, l_ik_25, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_25, l_jk_476, s_row[27]);
            }
            float l_jk_477 = __shfl_sync(0xFFFFFFFF, l_ik_25, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_25, l_jk_477, s_row[28]);
            }
            float l_jk_478 = __shfl_sync(0xFFFFFFFF, l_ik_25, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_25, l_jk_478, s_row[29]);
            }
            float l_jk_479 = __shfl_sync(0xFFFFFFFF, l_ik_25, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_25, l_jk_479, s_row[30]);
            }
            float l_jk_480 = __shfl_sync(0xFFFFFFFF, l_ik_25, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_25, l_jk_480, s_row[31]);
            }
            float piv_26 = __shfl_sync(0xFFFFFFFF, s_row[26], 26);
            int valid_k_26 = ((piv_26 > 1e-14f && piv_26 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_258 = rsqrtf(piv_26);
            float inv_d_26 = ((valid_k_26 == 1) ? _rsqrt_258 : 0.0f);
            float l_ik_26 = ((lane >= 26 && lane < 32 && valid_k_26 == 1) ? s_row[26] * inv_d_26 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 26] = l_ik_26;
            }
            if (lane == 26) {
                red_smem[26] = inv_d_26;
            }
            float l_jk_481 = __shfl_sync(0xFFFFFFFF, l_ik_26, 27);
            if (lane >= 27 && lane < 32) {
                s_row[27] = __fmaf_rn(-l_ik_26, l_jk_481, s_row[27]);
            }
            float l_jk_482 = __shfl_sync(0xFFFFFFFF, l_ik_26, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_26, l_jk_482, s_row[28]);
            }
            float l_jk_483 = __shfl_sync(0xFFFFFFFF, l_ik_26, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_26, l_jk_483, s_row[29]);
            }
            float l_jk_484 = __shfl_sync(0xFFFFFFFF, l_ik_26, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_26, l_jk_484, s_row[30]);
            }
            float l_jk_485 = __shfl_sync(0xFFFFFFFF, l_ik_26, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_26, l_jk_485, s_row[31]);
            }
            float piv_27 = __shfl_sync(0xFFFFFFFF, s_row[27], 27);
            int valid_k_27 = ((piv_27 > 1e-14f && piv_27 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_259 = rsqrtf(piv_27);
            float inv_d_27 = ((valid_k_27 == 1) ? _rsqrt_259 : 0.0f);
            float l_ik_27 = ((lane >= 27 && lane < 32 && valid_k_27 == 1) ? s_row[27] * inv_d_27 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 27] = l_ik_27;
            }
            if (lane == 27) {
                red_smem[27] = inv_d_27;
            }
            float l_jk_486 = __shfl_sync(0xFFFFFFFF, l_ik_27, 28);
            if (lane >= 28 && lane < 32) {
                s_row[28] = __fmaf_rn(-l_ik_27, l_jk_486, s_row[28]);
            }
            float l_jk_487 = __shfl_sync(0xFFFFFFFF, l_ik_27, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_27, l_jk_487, s_row[29]);
            }
            float l_jk_488 = __shfl_sync(0xFFFFFFFF, l_ik_27, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_27, l_jk_488, s_row[30]);
            }
            float l_jk_489 = __shfl_sync(0xFFFFFFFF, l_ik_27, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_27, l_jk_489, s_row[31]);
            }
            float piv_28 = __shfl_sync(0xFFFFFFFF, s_row[28], 28);
            int valid_k_28 = ((piv_28 > 1e-14f && piv_28 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_260 = rsqrtf(piv_28);
            float inv_d_28 = ((valid_k_28 == 1) ? _rsqrt_260 : 0.0f);
            float l_ik_28 = ((lane >= 28 && lane < 32 && valid_k_28 == 1) ? s_row[28] * inv_d_28 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 28] = l_ik_28;
            }
            if (lane == 28) {
                red_smem[28] = inv_d_28;
            }
            float l_jk_490 = __shfl_sync(0xFFFFFFFF, l_ik_28, 29);
            if (lane >= 29 && lane < 32) {
                s_row[29] = __fmaf_rn(-l_ik_28, l_jk_490, s_row[29]);
            }
            float l_jk_491 = __shfl_sync(0xFFFFFFFF, l_ik_28, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_28, l_jk_491, s_row[30]);
            }
            float l_jk_492 = __shfl_sync(0xFFFFFFFF, l_ik_28, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_28, l_jk_492, s_row[31]);
            }
            float piv_29 = __shfl_sync(0xFFFFFFFF, s_row[29], 29);
            int valid_k_29 = ((piv_29 > 1e-14f && piv_29 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_261 = rsqrtf(piv_29);
            float inv_d_29 = ((valid_k_29 == 1) ? _rsqrt_261 : 0.0f);
            float l_ik_29 = ((lane >= 29 && lane < 32 && valid_k_29 == 1) ? s_row[29] * inv_d_29 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 29] = l_ik_29;
            }
            if (lane == 29) {
                red_smem[29] = inv_d_29;
            }
            float l_jk_493 = __shfl_sync(0xFFFFFFFF, l_ik_29, 30);
            if (lane >= 30 && lane < 32) {
                s_row[30] = __fmaf_rn(-l_ik_29, l_jk_493, s_row[30]);
            }
            float l_jk_494 = __shfl_sync(0xFFFFFFFF, l_ik_29, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_29, l_jk_494, s_row[31]);
            }
            float piv_30 = __shfl_sync(0xFFFFFFFF, s_row[30], 30);
            int valid_k_30 = ((piv_30 > 1e-14f && piv_30 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_262 = rsqrtf(piv_30);
            float inv_d_30 = ((valid_k_30 == 1) ? _rsqrt_262 : 0.0f);
            float l_ik_30 = ((lane >= 30 && lane < 32 && valid_k_30 == 1) ? s_row[30] * inv_d_30 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 30] = l_ik_30;
            }
            if (lane == 30) {
                red_smem[30] = inv_d_30;
            }
            float l_jk_495 = __shfl_sync(0xFFFFFFFF, l_ik_30, 31);
            if (lane >= 31 && lane < 32) {
                s_row[31] = __fmaf_rn(-l_ik_30, l_jk_495, s_row[31]);
            }
            float piv_31 = __shfl_sync(0xFFFFFFFF, s_row[31], 31);
            int valid_k_31 = ((piv_31 > 1e-14f && piv_31 > s_diag0 * 1e-10f) ? 1 : 0);
            float _rsqrt_263 = rsqrtf(piv_31);
            float inv_d_31 = ((valid_k_31 == 1) ? _rsqrt_263 : 0.0f);
            float l_ik_31 = ((lane >= 31 && lane < 32 && valid_k_31 == 1) ? s_row[31] * inv_d_31 : 0.0f);
            if (lane < 32) {
                s_smem[lane * 33 + 31] = l_ik_31;
            }
            if (lane == 31) {
                red_smem[31] = inv_d_31;
            }
        }
        __syncthreads();
        if (tid < 128) {
            alignas(8) float b_row[32];
            int y_row_off = tid * 33;
            float val_0 = y_smem[y_row_off];
            int l_off_0 = 0;
            float bj_0 = val_0 * red_smem[0];
            b_row[0] = bj_0;
            b_smem[y_row_off] = bj_0;
            float val_1 = y_smem[y_row_off + 1];
            int l_off_1 = 33;
            val_1 = __fmaf_rn(-s_smem[l_off_1], b_row[0], val_1);
            float bj_1 = val_1 * red_smem[1];
            b_row[1] = bj_1;
            b_smem[y_row_off + 1] = bj_1;
            float val_2 = y_smem[y_row_off + 2];
            int l_off_2 = 66;
            val_2 = __fmaf_rn(-s_smem[l_off_2], b_row[0], val_2);
            val_2 = __fmaf_rn(-s_smem[l_off_2 + 1], b_row[1], val_2);
            float bj_2 = val_2 * red_smem[2];
            b_row[2] = bj_2;
            b_smem[y_row_off + 2] = bj_2;
            float val_3 = y_smem[y_row_off + 3];
            int l_off_3 = 99;
            val_3 = __fmaf_rn(-s_smem[l_off_3], b_row[0], val_3);
            val_3 = __fmaf_rn(-s_smem[l_off_3 + 1], b_row[1], val_3);
            val_3 = __fmaf_rn(-s_smem[l_off_3 + 2], b_row[2], val_3);
            float bj_3 = val_3 * red_smem[3];
            b_row[3] = bj_3;
            b_smem[y_row_off + 3] = bj_3;
            float val_4 = y_smem[y_row_off + 4];
            int l_off_4 = 132;
            val_4 = __fmaf_rn(-s_smem[l_off_4], b_row[0], val_4);
            val_4 = __fmaf_rn(-s_smem[l_off_4 + 1], b_row[1], val_4);
            val_4 = __fmaf_rn(-s_smem[l_off_4 + 2], b_row[2], val_4);
            val_4 = __fmaf_rn(-s_smem[l_off_4 + 3], b_row[3], val_4);
            float bj_4 = val_4 * red_smem[4];
            b_row[4] = bj_4;
            b_smem[y_row_off + 4] = bj_4;
            float val_5 = y_smem[y_row_off + 5];
            int l_off_5 = 165;
            val_5 = __fmaf_rn(-s_smem[l_off_5], b_row[0], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 1], b_row[1], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 2], b_row[2], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 3], b_row[3], val_5);
            val_5 = __fmaf_rn(-s_smem[l_off_5 + 4], b_row[4], val_5);
            float bj_5 = val_5 * red_smem[5];
            b_row[5] = bj_5;
            b_smem[y_row_off + 5] = bj_5;
            float val_6 = y_smem[y_row_off + 6];
            int l_off_6 = 198;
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
            int l_off_7 = 231;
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
            int l_off_8 = 264;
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
            int l_off_9 = 297;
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
            int l_off_10 = 330;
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
            int l_off_11 = 363;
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
            int l_off_12 = 396;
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
            int l_off_13 = 429;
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
            int l_off_14 = 462;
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
            int l_off_15 = 495;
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
            float val_16 = y_smem[y_row_off + 16];
            int l_off_16 = 528;
            val_16 = __fmaf_rn(-s_smem[l_off_16], b_row[0], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 1], b_row[1], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 2], b_row[2], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 3], b_row[3], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 4], b_row[4], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 5], b_row[5], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 6], b_row[6], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 7], b_row[7], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 8], b_row[8], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 9], b_row[9], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 10], b_row[10], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 11], b_row[11], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 12], b_row[12], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 13], b_row[13], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 14], b_row[14], val_16);
            val_16 = __fmaf_rn(-s_smem[l_off_16 + 15], b_row[15], val_16);
            float bj_16 = val_16 * red_smem[16];
            b_row[16] = bj_16;
            b_smem[y_row_off + 16] = bj_16;
            float val_17 = y_smem[y_row_off + 17];
            int l_off_17 = 561;
            val_17 = __fmaf_rn(-s_smem[l_off_17], b_row[0], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 1], b_row[1], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 2], b_row[2], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 3], b_row[3], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 4], b_row[4], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 5], b_row[5], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 6], b_row[6], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 7], b_row[7], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 8], b_row[8], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 9], b_row[9], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 10], b_row[10], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 11], b_row[11], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 12], b_row[12], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 13], b_row[13], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 14], b_row[14], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 15], b_row[15], val_17);
            val_17 = __fmaf_rn(-s_smem[l_off_17 + 16], b_row[16], val_17);
            float bj_17 = val_17 * red_smem[17];
            b_row[17] = bj_17;
            b_smem[y_row_off + 17] = bj_17;
            float val_18 = y_smem[y_row_off + 18];
            int l_off_18 = 594;
            val_18 = __fmaf_rn(-s_smem[l_off_18], b_row[0], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 1], b_row[1], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 2], b_row[2], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 3], b_row[3], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 4], b_row[4], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 5], b_row[5], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 6], b_row[6], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 7], b_row[7], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 8], b_row[8], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 9], b_row[9], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 10], b_row[10], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 11], b_row[11], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 12], b_row[12], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 13], b_row[13], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 14], b_row[14], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 15], b_row[15], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 16], b_row[16], val_18);
            val_18 = __fmaf_rn(-s_smem[l_off_18 + 17], b_row[17], val_18);
            float bj_18 = val_18 * red_smem[18];
            b_row[18] = bj_18;
            b_smem[y_row_off + 18] = bj_18;
            float val_19 = y_smem[y_row_off + 19];
            int l_off_19 = 627;
            val_19 = __fmaf_rn(-s_smem[l_off_19], b_row[0], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 1], b_row[1], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 2], b_row[2], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 3], b_row[3], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 4], b_row[4], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 5], b_row[5], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 6], b_row[6], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 7], b_row[7], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 8], b_row[8], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 9], b_row[9], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 10], b_row[10], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 11], b_row[11], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 12], b_row[12], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 13], b_row[13], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 14], b_row[14], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 15], b_row[15], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 16], b_row[16], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 17], b_row[17], val_19);
            val_19 = __fmaf_rn(-s_smem[l_off_19 + 18], b_row[18], val_19);
            float bj_19 = val_19 * red_smem[19];
            b_row[19] = bj_19;
            b_smem[y_row_off + 19] = bj_19;
            float val_20 = y_smem[y_row_off + 20];
            int l_off_20 = 660;
            val_20 = __fmaf_rn(-s_smem[l_off_20], b_row[0], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 1], b_row[1], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 2], b_row[2], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 3], b_row[3], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 4], b_row[4], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 5], b_row[5], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 6], b_row[6], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 7], b_row[7], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 8], b_row[8], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 9], b_row[9], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 10], b_row[10], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 11], b_row[11], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 12], b_row[12], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 13], b_row[13], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 14], b_row[14], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 15], b_row[15], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 16], b_row[16], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 17], b_row[17], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 18], b_row[18], val_20);
            val_20 = __fmaf_rn(-s_smem[l_off_20 + 19], b_row[19], val_20);
            float bj_20 = val_20 * red_smem[20];
            b_row[20] = bj_20;
            b_smem[y_row_off + 20] = bj_20;
            float val_21 = y_smem[y_row_off + 21];
            int l_off_21 = 693;
            val_21 = __fmaf_rn(-s_smem[l_off_21], b_row[0], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 1], b_row[1], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 2], b_row[2], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 3], b_row[3], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 4], b_row[4], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 5], b_row[5], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 6], b_row[6], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 7], b_row[7], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 8], b_row[8], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 9], b_row[9], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 10], b_row[10], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 11], b_row[11], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 12], b_row[12], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 13], b_row[13], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 14], b_row[14], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 15], b_row[15], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 16], b_row[16], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 17], b_row[17], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 18], b_row[18], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 19], b_row[19], val_21);
            val_21 = __fmaf_rn(-s_smem[l_off_21 + 20], b_row[20], val_21);
            float bj_21 = val_21 * red_smem[21];
            b_row[21] = bj_21;
            b_smem[y_row_off + 21] = bj_21;
            float val_22 = y_smem[y_row_off + 22];
            int l_off_22 = 726;
            val_22 = __fmaf_rn(-s_smem[l_off_22], b_row[0], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 1], b_row[1], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 2], b_row[2], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 3], b_row[3], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 4], b_row[4], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 5], b_row[5], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 6], b_row[6], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 7], b_row[7], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 8], b_row[8], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 9], b_row[9], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 10], b_row[10], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 11], b_row[11], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 12], b_row[12], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 13], b_row[13], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 14], b_row[14], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 15], b_row[15], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 16], b_row[16], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 17], b_row[17], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 18], b_row[18], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 19], b_row[19], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 20], b_row[20], val_22);
            val_22 = __fmaf_rn(-s_smem[l_off_22 + 21], b_row[21], val_22);
            float bj_22 = val_22 * red_smem[22];
            b_row[22] = bj_22;
            b_smem[y_row_off + 22] = bj_22;
            float val_23 = y_smem[y_row_off + 23];
            int l_off_23 = 759;
            val_23 = __fmaf_rn(-s_smem[l_off_23], b_row[0], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 1], b_row[1], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 2], b_row[2], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 3], b_row[3], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 4], b_row[4], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 5], b_row[5], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 6], b_row[6], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 7], b_row[7], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 8], b_row[8], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 9], b_row[9], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 10], b_row[10], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 11], b_row[11], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 12], b_row[12], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 13], b_row[13], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 14], b_row[14], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 15], b_row[15], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 16], b_row[16], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 17], b_row[17], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 18], b_row[18], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 19], b_row[19], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 20], b_row[20], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 21], b_row[21], val_23);
            val_23 = __fmaf_rn(-s_smem[l_off_23 + 22], b_row[22], val_23);
            float bj_23 = val_23 * red_smem[23];
            b_row[23] = bj_23;
            b_smem[y_row_off + 23] = bj_23;
            float val_24 = y_smem[y_row_off + 24];
            int l_off_24 = 792;
            val_24 = __fmaf_rn(-s_smem[l_off_24], b_row[0], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 1], b_row[1], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 2], b_row[2], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 3], b_row[3], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 4], b_row[4], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 5], b_row[5], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 6], b_row[6], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 7], b_row[7], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 8], b_row[8], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 9], b_row[9], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 10], b_row[10], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 11], b_row[11], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 12], b_row[12], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 13], b_row[13], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 14], b_row[14], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 15], b_row[15], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 16], b_row[16], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 17], b_row[17], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 18], b_row[18], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 19], b_row[19], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 20], b_row[20], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 21], b_row[21], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 22], b_row[22], val_24);
            val_24 = __fmaf_rn(-s_smem[l_off_24 + 23], b_row[23], val_24);
            float bj_24 = val_24 * red_smem[24];
            b_row[24] = bj_24;
            b_smem[y_row_off + 24] = bj_24;
            float val_25 = y_smem[y_row_off + 25];
            int l_off_25 = 825;
            val_25 = __fmaf_rn(-s_smem[l_off_25], b_row[0], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 1], b_row[1], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 2], b_row[2], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 3], b_row[3], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 4], b_row[4], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 5], b_row[5], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 6], b_row[6], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 7], b_row[7], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 8], b_row[8], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 9], b_row[9], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 10], b_row[10], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 11], b_row[11], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 12], b_row[12], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 13], b_row[13], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 14], b_row[14], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 15], b_row[15], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 16], b_row[16], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 17], b_row[17], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 18], b_row[18], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 19], b_row[19], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 20], b_row[20], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 21], b_row[21], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 22], b_row[22], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 23], b_row[23], val_25);
            val_25 = __fmaf_rn(-s_smem[l_off_25 + 24], b_row[24], val_25);
            float bj_25 = val_25 * red_smem[25];
            b_row[25] = bj_25;
            b_smem[y_row_off + 25] = bj_25;
            float val_26 = y_smem[y_row_off + 26];
            int l_off_26 = 858;
            val_26 = __fmaf_rn(-s_smem[l_off_26], b_row[0], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 1], b_row[1], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 2], b_row[2], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 3], b_row[3], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 4], b_row[4], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 5], b_row[5], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 6], b_row[6], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 7], b_row[7], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 8], b_row[8], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 9], b_row[9], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 10], b_row[10], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 11], b_row[11], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 12], b_row[12], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 13], b_row[13], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 14], b_row[14], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 15], b_row[15], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 16], b_row[16], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 17], b_row[17], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 18], b_row[18], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 19], b_row[19], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 20], b_row[20], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 21], b_row[21], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 22], b_row[22], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 23], b_row[23], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 24], b_row[24], val_26);
            val_26 = __fmaf_rn(-s_smem[l_off_26 + 25], b_row[25], val_26);
            float bj_26 = val_26 * red_smem[26];
            b_row[26] = bj_26;
            b_smem[y_row_off + 26] = bj_26;
            float val_27 = y_smem[y_row_off + 27];
            int l_off_27 = 891;
            val_27 = __fmaf_rn(-s_smem[l_off_27], b_row[0], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 1], b_row[1], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 2], b_row[2], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 3], b_row[3], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 4], b_row[4], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 5], b_row[5], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 6], b_row[6], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 7], b_row[7], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 8], b_row[8], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 9], b_row[9], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 10], b_row[10], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 11], b_row[11], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 12], b_row[12], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 13], b_row[13], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 14], b_row[14], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 15], b_row[15], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 16], b_row[16], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 17], b_row[17], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 18], b_row[18], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 19], b_row[19], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 20], b_row[20], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 21], b_row[21], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 22], b_row[22], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 23], b_row[23], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 24], b_row[24], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 25], b_row[25], val_27);
            val_27 = __fmaf_rn(-s_smem[l_off_27 + 26], b_row[26], val_27);
            float bj_27 = val_27 * red_smem[27];
            b_row[27] = bj_27;
            b_smem[y_row_off + 27] = bj_27;
            float val_28 = y_smem[y_row_off + 28];
            int l_off_28 = 924;
            val_28 = __fmaf_rn(-s_smem[l_off_28], b_row[0], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 1], b_row[1], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 2], b_row[2], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 3], b_row[3], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 4], b_row[4], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 5], b_row[5], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 6], b_row[6], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 7], b_row[7], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 8], b_row[8], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 9], b_row[9], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 10], b_row[10], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 11], b_row[11], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 12], b_row[12], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 13], b_row[13], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 14], b_row[14], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 15], b_row[15], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 16], b_row[16], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 17], b_row[17], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 18], b_row[18], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 19], b_row[19], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 20], b_row[20], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 21], b_row[21], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 22], b_row[22], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 23], b_row[23], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 24], b_row[24], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 25], b_row[25], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 26], b_row[26], val_28);
            val_28 = __fmaf_rn(-s_smem[l_off_28 + 27], b_row[27], val_28);
            float bj_28 = val_28 * red_smem[28];
            b_row[28] = bj_28;
            b_smem[y_row_off + 28] = bj_28;
            float val_29 = y_smem[y_row_off + 29];
            int l_off_29 = 957;
            val_29 = __fmaf_rn(-s_smem[l_off_29], b_row[0], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 1], b_row[1], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 2], b_row[2], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 3], b_row[3], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 4], b_row[4], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 5], b_row[5], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 6], b_row[6], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 7], b_row[7], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 8], b_row[8], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 9], b_row[9], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 10], b_row[10], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 11], b_row[11], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 12], b_row[12], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 13], b_row[13], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 14], b_row[14], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 15], b_row[15], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 16], b_row[16], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 17], b_row[17], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 18], b_row[18], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 19], b_row[19], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 20], b_row[20], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 21], b_row[21], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 22], b_row[22], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 23], b_row[23], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 24], b_row[24], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 25], b_row[25], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 26], b_row[26], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 27], b_row[27], val_29);
            val_29 = __fmaf_rn(-s_smem[l_off_29 + 28], b_row[28], val_29);
            float bj_29 = val_29 * red_smem[29];
            b_row[29] = bj_29;
            b_smem[y_row_off + 29] = bj_29;
            float val_30 = y_smem[y_row_off + 30];
            int l_off_30 = 990;
            val_30 = __fmaf_rn(-s_smem[l_off_30], b_row[0], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 1], b_row[1], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 2], b_row[2], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 3], b_row[3], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 4], b_row[4], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 5], b_row[5], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 6], b_row[6], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 7], b_row[7], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 8], b_row[8], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 9], b_row[9], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 10], b_row[10], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 11], b_row[11], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 12], b_row[12], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 13], b_row[13], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 14], b_row[14], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 15], b_row[15], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 16], b_row[16], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 17], b_row[17], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 18], b_row[18], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 19], b_row[19], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 20], b_row[20], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 21], b_row[21], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 22], b_row[22], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 23], b_row[23], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 24], b_row[24], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 25], b_row[25], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 26], b_row[26], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 27], b_row[27], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 28], b_row[28], val_30);
            val_30 = __fmaf_rn(-s_smem[l_off_30 + 29], b_row[29], val_30);
            float bj_30 = val_30 * red_smem[30];
            b_row[30] = bj_30;
            b_smem[y_row_off + 30] = bj_30;
            float val_31 = y_smem[y_row_off + 31];
            int l_off_31 = 1023;
            val_31 = __fmaf_rn(-s_smem[l_off_31], b_row[0], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 1], b_row[1], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 2], b_row[2], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 3], b_row[3], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 4], b_row[4], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 5], b_row[5], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 6], b_row[6], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 7], b_row[7], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 8], b_row[8], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 9], b_row[9], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 10], b_row[10], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 11], b_row[11], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 12], b_row[12], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 13], b_row[13], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 14], b_row[14], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 15], b_row[15], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 16], b_row[16], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 17], b_row[17], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 18], b_row[18], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 19], b_row[19], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 20], b_row[20], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 21], b_row[21], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 22], b_row[22], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 23], b_row[23], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 24], b_row[24], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 25], b_row[25], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 26], b_row[26], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 27], b_row[27], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 28], b_row[28], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 29], b_row[29], val_31);
            val_31 = __fmaf_rn(-s_smem[l_off_31 + 30], b_row[30], val_31);
            float bj_31 = val_31 * red_smem[31];
            b_row[31] = bj_31;
            b_smem[y_row_off + 31] = bj_31;
        }
        __syncthreads();
    }
    int lin_b_16 = tid;
    int row_h_16 = lin_b_16 / 32;
    int col_j_16 = lin_b_16 % 32;
    y_smem[row_h_16 * 33 + col_j_16] = b_smem[row_h_16 * 33 + col_j_16];
    int lin_b_17 = tid + 256;
    int row_h_17 = lin_b_17 / 32;
    int col_j_17 = lin_b_17 % 32;
    y_smem[row_h_17 * 33 + col_j_17] = b_smem[row_h_17 * 33 + col_j_17];
    int lin_b_18 = tid + 512;
    int row_h_18 = lin_b_18 / 32;
    int col_j_18 = lin_b_18 % 32;
    y_smem[row_h_18 * 33 + col_j_18] = b_smem[row_h_18 * 33 + col_j_18];
    int lin_b_19 = tid + 768;
    int row_h_19 = lin_b_19 / 32;
    int col_j_19 = lin_b_19 % 32;
    y_smem[row_h_19 * 33 + col_j_19] = b_smem[row_h_19 * 33 + col_j_19];
    int lin_b_20 = tid + 1024;
    int row_h_20 = lin_b_20 / 32;
    int col_j_20 = lin_b_20 % 32;
    y_smem[row_h_20 * 33 + col_j_20] = b_smem[row_h_20 * 33 + col_j_20];
    int lin_b_21 = tid + 1280;
    int row_h_21 = lin_b_21 / 32;
    int col_j_21 = lin_b_21 % 32;
    y_smem[row_h_21 * 33 + col_j_21] = b_smem[row_h_21 * 33 + col_j_21];
    int lin_b_22 = tid + 1536;
    int row_h_22 = lin_b_22 / 32;
    int col_j_22 = lin_b_22 % 32;
    y_smem[row_h_22 * 33 + col_j_22] = b_smem[row_h_22 * 33 + col_j_22];
    int lin_b_23 = tid + 1792;
    int row_h_23 = lin_b_23 / 32;
    int col_j_23 = lin_b_23 % 32;
    y_smem[row_h_23 * 33 + col_j_23] = b_smem[row_h_23 * 33 + col_j_23];
    int lin_b_24 = tid + 2048;
    int row_h_24 = lin_b_24 / 32;
    int col_j_24 = lin_b_24 % 32;
    y_smem[row_h_24 * 33 + col_j_24] = b_smem[row_h_24 * 33 + col_j_24];
    int lin_b_25 = tid + 2304;
    int row_h_25 = lin_b_25 / 32;
    int col_j_25 = lin_b_25 % 32;
    y_smem[row_h_25 * 33 + col_j_25] = b_smem[row_h_25 * 33 + col_j_25];
    int lin_b_26 = tid + 2560;
    int row_h_26 = lin_b_26 / 32;
    int col_j_26 = lin_b_26 % 32;
    y_smem[row_h_26 * 33 + col_j_26] = b_smem[row_h_26 * 33 + col_j_26];
    int lin_b_27 = tid + 2816;
    int row_h_27 = lin_b_27 / 32;
    int col_j_27 = lin_b_27 % 32;
    y_smem[row_h_27 * 33 + col_j_27] = b_smem[row_h_27 * 33 + col_j_27];
    int lin_b_28 = tid + 3072;
    int row_h_28 = lin_b_28 / 32;
    int col_j_28 = lin_b_28 % 32;
    y_smem[row_h_28 * 33 + col_j_28] = b_smem[row_h_28 * 33 + col_j_28];
    int lin_b_29 = tid + 3328;
    int row_h_29 = lin_b_29 / 32;
    int col_j_29 = lin_b_29 % 32;
    y_smem[row_h_29 * 33 + col_j_29] = b_smem[row_h_29 * 33 + col_j_29];
    int lin_b_30 = tid + 3584;
    int row_h_30 = lin_b_30 / 32;
    int col_j_30 = lin_b_30 % 32;
    y_smem[row_h_30 * 33 + col_j_30] = b_smem[row_h_30 * 33 + col_j_30];
    int lin_b_31 = tid + 3840;
    int row_h_31 = lin_b_31 / 32;
    int col_j_31 = lin_b_31 % 32;
    y_smem[row_h_31 * 33 + col_j_31] = b_smem[row_h_31 * 33 + col_j_31];
    __syncthreads();
    int idx_s_4 = tid;
    int si_4 = idx_s_4 / 32;
    int sj_4 = idx_s_4 % 32;
    if (si_4 >= sj_4) {
        float acc_s_4 = 0.0f;
        #pragma unroll 4
        for (int dd_4 = 0; dd_4 < 128; dd_4++) {
            acc_s_4 = __fmaf_rn(y_smem[dd_4 * 33 + si_4], y_smem[dd_4 * 33 + sj_4], acc_s_4);
        }
        s_smem[si_4 * 33 + sj_4] = acc_s_4;
    }
    int idx_s_5 = tid + 256;
    int si_5 = idx_s_5 / 32;
    int sj_5 = idx_s_5 % 32;
    if (si_5 >= sj_5) {
        float acc_s_5 = 0.0f;
        #pragma unroll 4
        for (int dd_5 = 0; dd_5 < 128; dd_5++) {
            acc_s_5 = __fmaf_rn(y_smem[dd_5 * 33 + si_5], y_smem[dd_5 * 33 + sj_5], acc_s_5);
        }
        s_smem[si_5 * 33 + sj_5] = acc_s_5;
    }
    int idx_s_6 = tid + 512;
    int si_6 = idx_s_6 / 32;
    int sj_6 = idx_s_6 % 32;
    if (si_6 >= sj_6) {
        float acc_s_6 = 0.0f;
        #pragma unroll 4
        for (int dd_6 = 0; dd_6 < 128; dd_6++) {
            acc_s_6 = __fmaf_rn(y_smem[dd_6 * 33 + si_6], y_smem[dd_6 * 33 + sj_6], acc_s_6);
        }
        s_smem[si_6 * 33 + sj_6] = acc_s_6;
    }
    int idx_s_7 = tid + 768;
    int si_7 = idx_s_7 / 32;
    int sj_7 = idx_s_7 % 32;
    if (si_7 >= sj_7) {
        float acc_s_7 = 0.0f;
        #pragma unroll 4
        for (int dd_7 = 0; dd_7 < 128; dd_7++) {
            acc_s_7 = __fmaf_rn(y_smem[dd_7 * 33 + si_7], y_smem[dd_7 * 33 + sj_7], acc_s_7);
        }
        s_smem[si_7 * 33 + sj_7] = acc_s_7;
    }
    __syncthreads();
    if (warp == 0) {
        alignas(8) float s_row_1[32];
        s_row_1[0] = ((lane < 32 && 0 <= lane) ? s_smem[lane * 33] : 0.0f);
        s_row_1[1] = ((lane < 32 && 1 <= lane) ? s_smem[lane * 33 + 1] : 0.0f);
        s_row_1[2] = ((lane < 32 && 2 <= lane) ? s_smem[lane * 33 + 2] : 0.0f);
        s_row_1[3] = ((lane < 32 && 3 <= lane) ? s_smem[lane * 33 + 3] : 0.0f);
        s_row_1[4] = ((lane < 32 && 4 <= lane) ? s_smem[lane * 33 + 4] : 0.0f);
        s_row_1[5] = ((lane < 32 && 5 <= lane) ? s_smem[lane * 33 + 5] : 0.0f);
        s_row_1[6] = ((lane < 32 && 6 <= lane) ? s_smem[lane * 33 + 6] : 0.0f);
        s_row_1[7] = ((lane < 32 && 7 <= lane) ? s_smem[lane * 33 + 7] : 0.0f);
        s_row_1[8] = ((lane < 32 && 8 <= lane) ? s_smem[lane * 33 + 8] : 0.0f);
        s_row_1[9] = ((lane < 32 && 9 <= lane) ? s_smem[lane * 33 + 9] : 0.0f);
        s_row_1[10] = ((lane < 32 && 10 <= lane) ? s_smem[lane * 33 + 10] : 0.0f);
        s_row_1[11] = ((lane < 32 && 11 <= lane) ? s_smem[lane * 33 + 11] : 0.0f);
        s_row_1[12] = ((lane < 32 && 12 <= lane) ? s_smem[lane * 33 + 12] : 0.0f);
        s_row_1[13] = ((lane < 32 && 13 <= lane) ? s_smem[lane * 33 + 13] : 0.0f);
        s_row_1[14] = ((lane < 32 && 14 <= lane) ? s_smem[lane * 33 + 14] : 0.0f);
        s_row_1[15] = ((lane < 32 && 15 <= lane) ? s_smem[lane * 33 + 15] : 0.0f);
        s_row_1[16] = ((lane < 32 && 16 <= lane) ? s_smem[lane * 33 + 16] : 0.0f);
        s_row_1[17] = ((lane < 32 && 17 <= lane) ? s_smem[lane * 33 + 17] : 0.0f);
        s_row_1[18] = ((lane < 32 && 18 <= lane) ? s_smem[lane * 33 + 18] : 0.0f);
        s_row_1[19] = ((lane < 32 && 19 <= lane) ? s_smem[lane * 33 + 19] : 0.0f);
        s_row_1[20] = ((lane < 32 && 20 <= lane) ? s_smem[lane * 33 + 20] : 0.0f);
        s_row_1[21] = ((lane < 32 && 21 <= lane) ? s_smem[lane * 33 + 21] : 0.0f);
        s_row_1[22] = ((lane < 32 && 22 <= lane) ? s_smem[lane * 33 + 22] : 0.0f);
        s_row_1[23] = ((lane < 32 && 23 <= lane) ? s_smem[lane * 33 + 23] : 0.0f);
        s_row_1[24] = ((lane < 32 && 24 <= lane) ? s_smem[lane * 33 + 24] : 0.0f);
        s_row_1[25] = ((lane < 32 && 25 <= lane) ? s_smem[lane * 33 + 25] : 0.0f);
        s_row_1[26] = ((lane < 32 && 26 <= lane) ? s_smem[lane * 33 + 26] : 0.0f);
        s_row_1[27] = ((lane < 32 && 27 <= lane) ? s_smem[lane * 33 + 27] : 0.0f);
        s_row_1[28] = ((lane < 32 && 28 <= lane) ? s_smem[lane * 33 + 28] : 0.0f);
        s_row_1[29] = ((lane < 32 && 29 <= lane) ? s_smem[lane * 33 + 29] : 0.0f);
        s_row_1[30] = ((lane < 32 && 30 <= lane) ? s_smem[lane * 33 + 30] : 0.0f);
        s_row_1[31] = ((lane < 32 && 31 <= lane) ? s_smem[lane * 33 + 31] : 0.0f);
        float s_diag_self_1 = ((lane < 32) ? s_smem[lane * 33 + lane] : 0.0f);
        float s_diag0_1 = __shfl_sync(0xFFFFFFFF, s_diag_self_1, 0);
        float piv_32 = __shfl_sync(0xFFFFFFFF, s_row_1[0], 0);
        int valid_k_32 = ((piv_32 > 1e-14f && piv_32 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_264 = rsqrtf(piv_32);
        float inv_d_32 = ((valid_k_32 == 1) ? _rsqrt_264 : 0.0f);
        float l_ik_32 = ((lane >= 0 && lane < 32 && valid_k_32 == 1) ? s_row_1[0] * inv_d_32 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33] = l_ik_32;
        }
        if (lane == 0) {
            red_smem[0] = inv_d_32;
        }
        float l_jk_496 = __shfl_sync(0xFFFFFFFF, l_ik_32, 1);
        if (lane >= 1 && lane < 32) {
            s_row_1[1] = __fmaf_rn(-l_ik_32, l_jk_496, s_row_1[1]);
        }
        float l_jk_497 = __shfl_sync(0xFFFFFFFF, l_ik_32, 2);
        if (lane >= 2 && lane < 32) {
            s_row_1[2] = __fmaf_rn(-l_ik_32, l_jk_497, s_row_1[2]);
        }
        float l_jk_498 = __shfl_sync(0xFFFFFFFF, l_ik_32, 3);
        if (lane >= 3 && lane < 32) {
            s_row_1[3] = __fmaf_rn(-l_ik_32, l_jk_498, s_row_1[3]);
        }
        float l_jk_499 = __shfl_sync(0xFFFFFFFF, l_ik_32, 4);
        if (lane >= 4 && lane < 32) {
            s_row_1[4] = __fmaf_rn(-l_ik_32, l_jk_499, s_row_1[4]);
        }
        float l_jk_500 = __shfl_sync(0xFFFFFFFF, l_ik_32, 5);
        if (lane >= 5 && lane < 32) {
            s_row_1[5] = __fmaf_rn(-l_ik_32, l_jk_500, s_row_1[5]);
        }
        float l_jk_501 = __shfl_sync(0xFFFFFFFF, l_ik_32, 6);
        if (lane >= 6 && lane < 32) {
            s_row_1[6] = __fmaf_rn(-l_ik_32, l_jk_501, s_row_1[6]);
        }
        float l_jk_502 = __shfl_sync(0xFFFFFFFF, l_ik_32, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_32, l_jk_502, s_row_1[7]);
        }
        float l_jk_503 = __shfl_sync(0xFFFFFFFF, l_ik_32, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_32, l_jk_503, s_row_1[8]);
        }
        float l_jk_504 = __shfl_sync(0xFFFFFFFF, l_ik_32, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_32, l_jk_504, s_row_1[9]);
        }
        float l_jk_505 = __shfl_sync(0xFFFFFFFF, l_ik_32, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_32, l_jk_505, s_row_1[10]);
        }
        float l_jk_506 = __shfl_sync(0xFFFFFFFF, l_ik_32, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_32, l_jk_506, s_row_1[11]);
        }
        float l_jk_507 = __shfl_sync(0xFFFFFFFF, l_ik_32, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_32, l_jk_507, s_row_1[12]);
        }
        float l_jk_508 = __shfl_sync(0xFFFFFFFF, l_ik_32, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_32, l_jk_508, s_row_1[13]);
        }
        float l_jk_509 = __shfl_sync(0xFFFFFFFF, l_ik_32, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_32, l_jk_509, s_row_1[14]);
        }
        float l_jk_510 = __shfl_sync(0xFFFFFFFF, l_ik_32, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_32, l_jk_510, s_row_1[15]);
        }
        float l_jk_511 = __shfl_sync(0xFFFFFFFF, l_ik_32, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_32, l_jk_511, s_row_1[16]);
        }
        float l_jk_512 = __shfl_sync(0xFFFFFFFF, l_ik_32, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_32, l_jk_512, s_row_1[17]);
        }
        float l_jk_513 = __shfl_sync(0xFFFFFFFF, l_ik_32, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_32, l_jk_513, s_row_1[18]);
        }
        float l_jk_514 = __shfl_sync(0xFFFFFFFF, l_ik_32, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_32, l_jk_514, s_row_1[19]);
        }
        float l_jk_515 = __shfl_sync(0xFFFFFFFF, l_ik_32, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_32, l_jk_515, s_row_1[20]);
        }
        float l_jk_516 = __shfl_sync(0xFFFFFFFF, l_ik_32, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_32, l_jk_516, s_row_1[21]);
        }
        float l_jk_517 = __shfl_sync(0xFFFFFFFF, l_ik_32, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_32, l_jk_517, s_row_1[22]);
        }
        float l_jk_518 = __shfl_sync(0xFFFFFFFF, l_ik_32, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_32, l_jk_518, s_row_1[23]);
        }
        float l_jk_519 = __shfl_sync(0xFFFFFFFF, l_ik_32, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_32, l_jk_519, s_row_1[24]);
        }
        float l_jk_520 = __shfl_sync(0xFFFFFFFF, l_ik_32, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_32, l_jk_520, s_row_1[25]);
        }
        float l_jk_521 = __shfl_sync(0xFFFFFFFF, l_ik_32, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_32, l_jk_521, s_row_1[26]);
        }
        float l_jk_522 = __shfl_sync(0xFFFFFFFF, l_ik_32, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_32, l_jk_522, s_row_1[27]);
        }
        float l_jk_523 = __shfl_sync(0xFFFFFFFF, l_ik_32, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_32, l_jk_523, s_row_1[28]);
        }
        float l_jk_524 = __shfl_sync(0xFFFFFFFF, l_ik_32, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_32, l_jk_524, s_row_1[29]);
        }
        float l_jk_525 = __shfl_sync(0xFFFFFFFF, l_ik_32, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_32, l_jk_525, s_row_1[30]);
        }
        float l_jk_526 = __shfl_sync(0xFFFFFFFF, l_ik_32, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_32, l_jk_526, s_row_1[31]);
        }
        float piv_33 = __shfl_sync(0xFFFFFFFF, s_row_1[1], 1);
        int valid_k_33 = ((piv_33 > 1e-14f && piv_33 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_265 = rsqrtf(piv_33);
        float inv_d_33 = ((valid_k_33 == 1) ? _rsqrt_265 : 0.0f);
        float l_ik_33 = ((lane >= 1 && lane < 32 && valid_k_33 == 1) ? s_row_1[1] * inv_d_33 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 1] = l_ik_33;
        }
        if (lane == 1) {
            red_smem[1] = inv_d_33;
        }
        float l_jk_527 = __shfl_sync(0xFFFFFFFF, l_ik_33, 2);
        if (lane >= 2 && lane < 32) {
            s_row_1[2] = __fmaf_rn(-l_ik_33, l_jk_527, s_row_1[2]);
        }
        float l_jk_528 = __shfl_sync(0xFFFFFFFF, l_ik_33, 3);
        if (lane >= 3 && lane < 32) {
            s_row_1[3] = __fmaf_rn(-l_ik_33, l_jk_528, s_row_1[3]);
        }
        float l_jk_529 = __shfl_sync(0xFFFFFFFF, l_ik_33, 4);
        if (lane >= 4 && lane < 32) {
            s_row_1[4] = __fmaf_rn(-l_ik_33, l_jk_529, s_row_1[4]);
        }
        float l_jk_530 = __shfl_sync(0xFFFFFFFF, l_ik_33, 5);
        if (lane >= 5 && lane < 32) {
            s_row_1[5] = __fmaf_rn(-l_ik_33, l_jk_530, s_row_1[5]);
        }
        float l_jk_531 = __shfl_sync(0xFFFFFFFF, l_ik_33, 6);
        if (lane >= 6 && lane < 32) {
            s_row_1[6] = __fmaf_rn(-l_ik_33, l_jk_531, s_row_1[6]);
        }
        float l_jk_532 = __shfl_sync(0xFFFFFFFF, l_ik_33, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_33, l_jk_532, s_row_1[7]);
        }
        float l_jk_533 = __shfl_sync(0xFFFFFFFF, l_ik_33, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_33, l_jk_533, s_row_1[8]);
        }
        float l_jk_534 = __shfl_sync(0xFFFFFFFF, l_ik_33, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_33, l_jk_534, s_row_1[9]);
        }
        float l_jk_535 = __shfl_sync(0xFFFFFFFF, l_ik_33, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_33, l_jk_535, s_row_1[10]);
        }
        float l_jk_536 = __shfl_sync(0xFFFFFFFF, l_ik_33, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_33, l_jk_536, s_row_1[11]);
        }
        float l_jk_537 = __shfl_sync(0xFFFFFFFF, l_ik_33, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_33, l_jk_537, s_row_1[12]);
        }
        float l_jk_538 = __shfl_sync(0xFFFFFFFF, l_ik_33, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_33, l_jk_538, s_row_1[13]);
        }
        float l_jk_539 = __shfl_sync(0xFFFFFFFF, l_ik_33, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_33, l_jk_539, s_row_1[14]);
        }
        float l_jk_540 = __shfl_sync(0xFFFFFFFF, l_ik_33, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_33, l_jk_540, s_row_1[15]);
        }
        float l_jk_541 = __shfl_sync(0xFFFFFFFF, l_ik_33, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_33, l_jk_541, s_row_1[16]);
        }
        float l_jk_542 = __shfl_sync(0xFFFFFFFF, l_ik_33, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_33, l_jk_542, s_row_1[17]);
        }
        float l_jk_543 = __shfl_sync(0xFFFFFFFF, l_ik_33, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_33, l_jk_543, s_row_1[18]);
        }
        float l_jk_544 = __shfl_sync(0xFFFFFFFF, l_ik_33, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_33, l_jk_544, s_row_1[19]);
        }
        float l_jk_545 = __shfl_sync(0xFFFFFFFF, l_ik_33, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_33, l_jk_545, s_row_1[20]);
        }
        float l_jk_546 = __shfl_sync(0xFFFFFFFF, l_ik_33, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_33, l_jk_546, s_row_1[21]);
        }
        float l_jk_547 = __shfl_sync(0xFFFFFFFF, l_ik_33, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_33, l_jk_547, s_row_1[22]);
        }
        float l_jk_548 = __shfl_sync(0xFFFFFFFF, l_ik_33, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_33, l_jk_548, s_row_1[23]);
        }
        float l_jk_549 = __shfl_sync(0xFFFFFFFF, l_ik_33, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_33, l_jk_549, s_row_1[24]);
        }
        float l_jk_550 = __shfl_sync(0xFFFFFFFF, l_ik_33, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_33, l_jk_550, s_row_1[25]);
        }
        float l_jk_551 = __shfl_sync(0xFFFFFFFF, l_ik_33, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_33, l_jk_551, s_row_1[26]);
        }
        float l_jk_552 = __shfl_sync(0xFFFFFFFF, l_ik_33, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_33, l_jk_552, s_row_1[27]);
        }
        float l_jk_553 = __shfl_sync(0xFFFFFFFF, l_ik_33, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_33, l_jk_553, s_row_1[28]);
        }
        float l_jk_554 = __shfl_sync(0xFFFFFFFF, l_ik_33, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_33, l_jk_554, s_row_1[29]);
        }
        float l_jk_555 = __shfl_sync(0xFFFFFFFF, l_ik_33, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_33, l_jk_555, s_row_1[30]);
        }
        float l_jk_556 = __shfl_sync(0xFFFFFFFF, l_ik_33, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_33, l_jk_556, s_row_1[31]);
        }
        float piv_34 = __shfl_sync(0xFFFFFFFF, s_row_1[2], 2);
        int valid_k_34 = ((piv_34 > 1e-14f && piv_34 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_266 = rsqrtf(piv_34);
        float inv_d_34 = ((valid_k_34 == 1) ? _rsqrt_266 : 0.0f);
        float l_ik_34 = ((lane >= 2 && lane < 32 && valid_k_34 == 1) ? s_row_1[2] * inv_d_34 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 2] = l_ik_34;
        }
        if (lane == 2) {
            red_smem[2] = inv_d_34;
        }
        float l_jk_557 = __shfl_sync(0xFFFFFFFF, l_ik_34, 3);
        if (lane >= 3 && lane < 32) {
            s_row_1[3] = __fmaf_rn(-l_ik_34, l_jk_557, s_row_1[3]);
        }
        float l_jk_558 = __shfl_sync(0xFFFFFFFF, l_ik_34, 4);
        if (lane >= 4 && lane < 32) {
            s_row_1[4] = __fmaf_rn(-l_ik_34, l_jk_558, s_row_1[4]);
        }
        float l_jk_559 = __shfl_sync(0xFFFFFFFF, l_ik_34, 5);
        if (lane >= 5 && lane < 32) {
            s_row_1[5] = __fmaf_rn(-l_ik_34, l_jk_559, s_row_1[5]);
        }
        float l_jk_560 = __shfl_sync(0xFFFFFFFF, l_ik_34, 6);
        if (lane >= 6 && lane < 32) {
            s_row_1[6] = __fmaf_rn(-l_ik_34, l_jk_560, s_row_1[6]);
        }
        float l_jk_561 = __shfl_sync(0xFFFFFFFF, l_ik_34, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_34, l_jk_561, s_row_1[7]);
        }
        float l_jk_562 = __shfl_sync(0xFFFFFFFF, l_ik_34, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_34, l_jk_562, s_row_1[8]);
        }
        float l_jk_563 = __shfl_sync(0xFFFFFFFF, l_ik_34, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_34, l_jk_563, s_row_1[9]);
        }
        float l_jk_564 = __shfl_sync(0xFFFFFFFF, l_ik_34, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_34, l_jk_564, s_row_1[10]);
        }
        float l_jk_565 = __shfl_sync(0xFFFFFFFF, l_ik_34, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_34, l_jk_565, s_row_1[11]);
        }
        float l_jk_566 = __shfl_sync(0xFFFFFFFF, l_ik_34, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_34, l_jk_566, s_row_1[12]);
        }
        float l_jk_567 = __shfl_sync(0xFFFFFFFF, l_ik_34, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_34, l_jk_567, s_row_1[13]);
        }
        float l_jk_568 = __shfl_sync(0xFFFFFFFF, l_ik_34, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_34, l_jk_568, s_row_1[14]);
        }
        float l_jk_569 = __shfl_sync(0xFFFFFFFF, l_ik_34, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_34, l_jk_569, s_row_1[15]);
        }
        float l_jk_570 = __shfl_sync(0xFFFFFFFF, l_ik_34, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_34, l_jk_570, s_row_1[16]);
        }
        float l_jk_571 = __shfl_sync(0xFFFFFFFF, l_ik_34, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_34, l_jk_571, s_row_1[17]);
        }
        float l_jk_572 = __shfl_sync(0xFFFFFFFF, l_ik_34, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_34, l_jk_572, s_row_1[18]);
        }
        float l_jk_573 = __shfl_sync(0xFFFFFFFF, l_ik_34, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_34, l_jk_573, s_row_1[19]);
        }
        float l_jk_574 = __shfl_sync(0xFFFFFFFF, l_ik_34, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_34, l_jk_574, s_row_1[20]);
        }
        float l_jk_575 = __shfl_sync(0xFFFFFFFF, l_ik_34, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_34, l_jk_575, s_row_1[21]);
        }
        float l_jk_576 = __shfl_sync(0xFFFFFFFF, l_ik_34, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_34, l_jk_576, s_row_1[22]);
        }
        float l_jk_577 = __shfl_sync(0xFFFFFFFF, l_ik_34, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_34, l_jk_577, s_row_1[23]);
        }
        float l_jk_578 = __shfl_sync(0xFFFFFFFF, l_ik_34, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_34, l_jk_578, s_row_1[24]);
        }
        float l_jk_579 = __shfl_sync(0xFFFFFFFF, l_ik_34, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_34, l_jk_579, s_row_1[25]);
        }
        float l_jk_580 = __shfl_sync(0xFFFFFFFF, l_ik_34, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_34, l_jk_580, s_row_1[26]);
        }
        float l_jk_581 = __shfl_sync(0xFFFFFFFF, l_ik_34, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_34, l_jk_581, s_row_1[27]);
        }
        float l_jk_582 = __shfl_sync(0xFFFFFFFF, l_ik_34, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_34, l_jk_582, s_row_1[28]);
        }
        float l_jk_583 = __shfl_sync(0xFFFFFFFF, l_ik_34, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_34, l_jk_583, s_row_1[29]);
        }
        float l_jk_584 = __shfl_sync(0xFFFFFFFF, l_ik_34, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_34, l_jk_584, s_row_1[30]);
        }
        float l_jk_585 = __shfl_sync(0xFFFFFFFF, l_ik_34, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_34, l_jk_585, s_row_1[31]);
        }
        float piv_35 = __shfl_sync(0xFFFFFFFF, s_row_1[3], 3);
        int valid_k_35 = ((piv_35 > 1e-14f && piv_35 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_267 = rsqrtf(piv_35);
        float inv_d_35 = ((valid_k_35 == 1) ? _rsqrt_267 : 0.0f);
        float l_ik_35 = ((lane >= 3 && lane < 32 && valid_k_35 == 1) ? s_row_1[3] * inv_d_35 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 3] = l_ik_35;
        }
        if (lane == 3) {
            red_smem[3] = inv_d_35;
        }
        float l_jk_586 = __shfl_sync(0xFFFFFFFF, l_ik_35, 4);
        if (lane >= 4 && lane < 32) {
            s_row_1[4] = __fmaf_rn(-l_ik_35, l_jk_586, s_row_1[4]);
        }
        float l_jk_587 = __shfl_sync(0xFFFFFFFF, l_ik_35, 5);
        if (lane >= 5 && lane < 32) {
            s_row_1[5] = __fmaf_rn(-l_ik_35, l_jk_587, s_row_1[5]);
        }
        float l_jk_588 = __shfl_sync(0xFFFFFFFF, l_ik_35, 6);
        if (lane >= 6 && lane < 32) {
            s_row_1[6] = __fmaf_rn(-l_ik_35, l_jk_588, s_row_1[6]);
        }
        float l_jk_589 = __shfl_sync(0xFFFFFFFF, l_ik_35, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_35, l_jk_589, s_row_1[7]);
        }
        float l_jk_590 = __shfl_sync(0xFFFFFFFF, l_ik_35, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_35, l_jk_590, s_row_1[8]);
        }
        float l_jk_591 = __shfl_sync(0xFFFFFFFF, l_ik_35, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_35, l_jk_591, s_row_1[9]);
        }
        float l_jk_592 = __shfl_sync(0xFFFFFFFF, l_ik_35, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_35, l_jk_592, s_row_1[10]);
        }
        float l_jk_593 = __shfl_sync(0xFFFFFFFF, l_ik_35, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_35, l_jk_593, s_row_1[11]);
        }
        float l_jk_594 = __shfl_sync(0xFFFFFFFF, l_ik_35, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_35, l_jk_594, s_row_1[12]);
        }
        float l_jk_595 = __shfl_sync(0xFFFFFFFF, l_ik_35, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_35, l_jk_595, s_row_1[13]);
        }
        float l_jk_596 = __shfl_sync(0xFFFFFFFF, l_ik_35, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_35, l_jk_596, s_row_1[14]);
        }
        float l_jk_597 = __shfl_sync(0xFFFFFFFF, l_ik_35, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_35, l_jk_597, s_row_1[15]);
        }
        float l_jk_598 = __shfl_sync(0xFFFFFFFF, l_ik_35, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_35, l_jk_598, s_row_1[16]);
        }
        float l_jk_599 = __shfl_sync(0xFFFFFFFF, l_ik_35, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_35, l_jk_599, s_row_1[17]);
        }
        float l_jk_600 = __shfl_sync(0xFFFFFFFF, l_ik_35, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_35, l_jk_600, s_row_1[18]);
        }
        float l_jk_601 = __shfl_sync(0xFFFFFFFF, l_ik_35, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_35, l_jk_601, s_row_1[19]);
        }
        float l_jk_602 = __shfl_sync(0xFFFFFFFF, l_ik_35, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_35, l_jk_602, s_row_1[20]);
        }
        float l_jk_603 = __shfl_sync(0xFFFFFFFF, l_ik_35, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_35, l_jk_603, s_row_1[21]);
        }
        float l_jk_604 = __shfl_sync(0xFFFFFFFF, l_ik_35, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_35, l_jk_604, s_row_1[22]);
        }
        float l_jk_605 = __shfl_sync(0xFFFFFFFF, l_ik_35, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_35, l_jk_605, s_row_1[23]);
        }
        float l_jk_606 = __shfl_sync(0xFFFFFFFF, l_ik_35, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_35, l_jk_606, s_row_1[24]);
        }
        float l_jk_607 = __shfl_sync(0xFFFFFFFF, l_ik_35, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_35, l_jk_607, s_row_1[25]);
        }
        float l_jk_608 = __shfl_sync(0xFFFFFFFF, l_ik_35, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_35, l_jk_608, s_row_1[26]);
        }
        float l_jk_609 = __shfl_sync(0xFFFFFFFF, l_ik_35, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_35, l_jk_609, s_row_1[27]);
        }
        float l_jk_610 = __shfl_sync(0xFFFFFFFF, l_ik_35, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_35, l_jk_610, s_row_1[28]);
        }
        float l_jk_611 = __shfl_sync(0xFFFFFFFF, l_ik_35, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_35, l_jk_611, s_row_1[29]);
        }
        float l_jk_612 = __shfl_sync(0xFFFFFFFF, l_ik_35, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_35, l_jk_612, s_row_1[30]);
        }
        float l_jk_613 = __shfl_sync(0xFFFFFFFF, l_ik_35, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_35, l_jk_613, s_row_1[31]);
        }
        float piv_36 = __shfl_sync(0xFFFFFFFF, s_row_1[4], 4);
        int valid_k_36 = ((piv_36 > 1e-14f && piv_36 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_268 = rsqrtf(piv_36);
        float inv_d_36 = ((valid_k_36 == 1) ? _rsqrt_268 : 0.0f);
        float l_ik_36 = ((lane >= 4 && lane < 32 && valid_k_36 == 1) ? s_row_1[4] * inv_d_36 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 4] = l_ik_36;
        }
        if (lane == 4) {
            red_smem[4] = inv_d_36;
        }
        float l_jk_614 = __shfl_sync(0xFFFFFFFF, l_ik_36, 5);
        if (lane >= 5 && lane < 32) {
            s_row_1[5] = __fmaf_rn(-l_ik_36, l_jk_614, s_row_1[5]);
        }
        float l_jk_615 = __shfl_sync(0xFFFFFFFF, l_ik_36, 6);
        if (lane >= 6 && lane < 32) {
            s_row_1[6] = __fmaf_rn(-l_ik_36, l_jk_615, s_row_1[6]);
        }
        float l_jk_616 = __shfl_sync(0xFFFFFFFF, l_ik_36, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_36, l_jk_616, s_row_1[7]);
        }
        float l_jk_617 = __shfl_sync(0xFFFFFFFF, l_ik_36, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_36, l_jk_617, s_row_1[8]);
        }
        float l_jk_618 = __shfl_sync(0xFFFFFFFF, l_ik_36, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_36, l_jk_618, s_row_1[9]);
        }
        float l_jk_619 = __shfl_sync(0xFFFFFFFF, l_ik_36, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_36, l_jk_619, s_row_1[10]);
        }
        float l_jk_620 = __shfl_sync(0xFFFFFFFF, l_ik_36, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_36, l_jk_620, s_row_1[11]);
        }
        float l_jk_621 = __shfl_sync(0xFFFFFFFF, l_ik_36, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_36, l_jk_621, s_row_1[12]);
        }
        float l_jk_622 = __shfl_sync(0xFFFFFFFF, l_ik_36, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_36, l_jk_622, s_row_1[13]);
        }
        float l_jk_623 = __shfl_sync(0xFFFFFFFF, l_ik_36, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_36, l_jk_623, s_row_1[14]);
        }
        float l_jk_624 = __shfl_sync(0xFFFFFFFF, l_ik_36, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_36, l_jk_624, s_row_1[15]);
        }
        float l_jk_625 = __shfl_sync(0xFFFFFFFF, l_ik_36, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_36, l_jk_625, s_row_1[16]);
        }
        float l_jk_626 = __shfl_sync(0xFFFFFFFF, l_ik_36, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_36, l_jk_626, s_row_1[17]);
        }
        float l_jk_627 = __shfl_sync(0xFFFFFFFF, l_ik_36, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_36, l_jk_627, s_row_1[18]);
        }
        float l_jk_628 = __shfl_sync(0xFFFFFFFF, l_ik_36, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_36, l_jk_628, s_row_1[19]);
        }
        float l_jk_629 = __shfl_sync(0xFFFFFFFF, l_ik_36, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_36, l_jk_629, s_row_1[20]);
        }
        float l_jk_630 = __shfl_sync(0xFFFFFFFF, l_ik_36, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_36, l_jk_630, s_row_1[21]);
        }
        float l_jk_631 = __shfl_sync(0xFFFFFFFF, l_ik_36, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_36, l_jk_631, s_row_1[22]);
        }
        float l_jk_632 = __shfl_sync(0xFFFFFFFF, l_ik_36, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_36, l_jk_632, s_row_1[23]);
        }
        float l_jk_633 = __shfl_sync(0xFFFFFFFF, l_ik_36, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_36, l_jk_633, s_row_1[24]);
        }
        float l_jk_634 = __shfl_sync(0xFFFFFFFF, l_ik_36, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_36, l_jk_634, s_row_1[25]);
        }
        float l_jk_635 = __shfl_sync(0xFFFFFFFF, l_ik_36, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_36, l_jk_635, s_row_1[26]);
        }
        float l_jk_636 = __shfl_sync(0xFFFFFFFF, l_ik_36, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_36, l_jk_636, s_row_1[27]);
        }
        float l_jk_637 = __shfl_sync(0xFFFFFFFF, l_ik_36, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_36, l_jk_637, s_row_1[28]);
        }
        float l_jk_638 = __shfl_sync(0xFFFFFFFF, l_ik_36, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_36, l_jk_638, s_row_1[29]);
        }
        float l_jk_639 = __shfl_sync(0xFFFFFFFF, l_ik_36, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_36, l_jk_639, s_row_1[30]);
        }
        float l_jk_640 = __shfl_sync(0xFFFFFFFF, l_ik_36, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_36, l_jk_640, s_row_1[31]);
        }
        float piv_37 = __shfl_sync(0xFFFFFFFF, s_row_1[5], 5);
        int valid_k_37 = ((piv_37 > 1e-14f && piv_37 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_269 = rsqrtf(piv_37);
        float inv_d_37 = ((valid_k_37 == 1) ? _rsqrt_269 : 0.0f);
        float l_ik_37 = ((lane >= 5 && lane < 32 && valid_k_37 == 1) ? s_row_1[5] * inv_d_37 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 5] = l_ik_37;
        }
        if (lane == 5) {
            red_smem[5] = inv_d_37;
        }
        float l_jk_641 = __shfl_sync(0xFFFFFFFF, l_ik_37, 6);
        if (lane >= 6 && lane < 32) {
            s_row_1[6] = __fmaf_rn(-l_ik_37, l_jk_641, s_row_1[6]);
        }
        float l_jk_642 = __shfl_sync(0xFFFFFFFF, l_ik_37, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_37, l_jk_642, s_row_1[7]);
        }
        float l_jk_643 = __shfl_sync(0xFFFFFFFF, l_ik_37, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_37, l_jk_643, s_row_1[8]);
        }
        float l_jk_644 = __shfl_sync(0xFFFFFFFF, l_ik_37, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_37, l_jk_644, s_row_1[9]);
        }
        float l_jk_645 = __shfl_sync(0xFFFFFFFF, l_ik_37, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_37, l_jk_645, s_row_1[10]);
        }
        float l_jk_646 = __shfl_sync(0xFFFFFFFF, l_ik_37, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_37, l_jk_646, s_row_1[11]);
        }
        float l_jk_647 = __shfl_sync(0xFFFFFFFF, l_ik_37, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_37, l_jk_647, s_row_1[12]);
        }
        float l_jk_648 = __shfl_sync(0xFFFFFFFF, l_ik_37, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_37, l_jk_648, s_row_1[13]);
        }
        float l_jk_649 = __shfl_sync(0xFFFFFFFF, l_ik_37, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_37, l_jk_649, s_row_1[14]);
        }
        float l_jk_650 = __shfl_sync(0xFFFFFFFF, l_ik_37, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_37, l_jk_650, s_row_1[15]);
        }
        float l_jk_651 = __shfl_sync(0xFFFFFFFF, l_ik_37, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_37, l_jk_651, s_row_1[16]);
        }
        float l_jk_652 = __shfl_sync(0xFFFFFFFF, l_ik_37, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_37, l_jk_652, s_row_1[17]);
        }
        float l_jk_653 = __shfl_sync(0xFFFFFFFF, l_ik_37, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_37, l_jk_653, s_row_1[18]);
        }
        float l_jk_654 = __shfl_sync(0xFFFFFFFF, l_ik_37, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_37, l_jk_654, s_row_1[19]);
        }
        float l_jk_655 = __shfl_sync(0xFFFFFFFF, l_ik_37, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_37, l_jk_655, s_row_1[20]);
        }
        float l_jk_656 = __shfl_sync(0xFFFFFFFF, l_ik_37, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_37, l_jk_656, s_row_1[21]);
        }
        float l_jk_657 = __shfl_sync(0xFFFFFFFF, l_ik_37, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_37, l_jk_657, s_row_1[22]);
        }
        float l_jk_658 = __shfl_sync(0xFFFFFFFF, l_ik_37, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_37, l_jk_658, s_row_1[23]);
        }
        float l_jk_659 = __shfl_sync(0xFFFFFFFF, l_ik_37, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_37, l_jk_659, s_row_1[24]);
        }
        float l_jk_660 = __shfl_sync(0xFFFFFFFF, l_ik_37, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_37, l_jk_660, s_row_1[25]);
        }
        float l_jk_661 = __shfl_sync(0xFFFFFFFF, l_ik_37, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_37, l_jk_661, s_row_1[26]);
        }
        float l_jk_662 = __shfl_sync(0xFFFFFFFF, l_ik_37, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_37, l_jk_662, s_row_1[27]);
        }
        float l_jk_663 = __shfl_sync(0xFFFFFFFF, l_ik_37, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_37, l_jk_663, s_row_1[28]);
        }
        float l_jk_664 = __shfl_sync(0xFFFFFFFF, l_ik_37, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_37, l_jk_664, s_row_1[29]);
        }
        float l_jk_665 = __shfl_sync(0xFFFFFFFF, l_ik_37, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_37, l_jk_665, s_row_1[30]);
        }
        float l_jk_666 = __shfl_sync(0xFFFFFFFF, l_ik_37, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_37, l_jk_666, s_row_1[31]);
        }
        float piv_38 = __shfl_sync(0xFFFFFFFF, s_row_1[6], 6);
        int valid_k_38 = ((piv_38 > 1e-14f && piv_38 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_270 = rsqrtf(piv_38);
        float inv_d_38 = ((valid_k_38 == 1) ? _rsqrt_270 : 0.0f);
        float l_ik_38 = ((lane >= 6 && lane < 32 && valid_k_38 == 1) ? s_row_1[6] * inv_d_38 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 6] = l_ik_38;
        }
        if (lane == 6) {
            red_smem[6] = inv_d_38;
        }
        float l_jk_667 = __shfl_sync(0xFFFFFFFF, l_ik_38, 7);
        if (lane >= 7 && lane < 32) {
            s_row_1[7] = __fmaf_rn(-l_ik_38, l_jk_667, s_row_1[7]);
        }
        float l_jk_668 = __shfl_sync(0xFFFFFFFF, l_ik_38, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_38, l_jk_668, s_row_1[8]);
        }
        float l_jk_669 = __shfl_sync(0xFFFFFFFF, l_ik_38, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_38, l_jk_669, s_row_1[9]);
        }
        float l_jk_670 = __shfl_sync(0xFFFFFFFF, l_ik_38, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_38, l_jk_670, s_row_1[10]);
        }
        float l_jk_671 = __shfl_sync(0xFFFFFFFF, l_ik_38, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_38, l_jk_671, s_row_1[11]);
        }
        float l_jk_672 = __shfl_sync(0xFFFFFFFF, l_ik_38, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_38, l_jk_672, s_row_1[12]);
        }
        float l_jk_673 = __shfl_sync(0xFFFFFFFF, l_ik_38, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_38, l_jk_673, s_row_1[13]);
        }
        float l_jk_674 = __shfl_sync(0xFFFFFFFF, l_ik_38, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_38, l_jk_674, s_row_1[14]);
        }
        float l_jk_675 = __shfl_sync(0xFFFFFFFF, l_ik_38, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_38, l_jk_675, s_row_1[15]);
        }
        float l_jk_676 = __shfl_sync(0xFFFFFFFF, l_ik_38, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_38, l_jk_676, s_row_1[16]);
        }
        float l_jk_677 = __shfl_sync(0xFFFFFFFF, l_ik_38, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_38, l_jk_677, s_row_1[17]);
        }
        float l_jk_678 = __shfl_sync(0xFFFFFFFF, l_ik_38, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_38, l_jk_678, s_row_1[18]);
        }
        float l_jk_679 = __shfl_sync(0xFFFFFFFF, l_ik_38, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_38, l_jk_679, s_row_1[19]);
        }
        float l_jk_680 = __shfl_sync(0xFFFFFFFF, l_ik_38, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_38, l_jk_680, s_row_1[20]);
        }
        float l_jk_681 = __shfl_sync(0xFFFFFFFF, l_ik_38, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_38, l_jk_681, s_row_1[21]);
        }
        float l_jk_682 = __shfl_sync(0xFFFFFFFF, l_ik_38, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_38, l_jk_682, s_row_1[22]);
        }
        float l_jk_683 = __shfl_sync(0xFFFFFFFF, l_ik_38, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_38, l_jk_683, s_row_1[23]);
        }
        float l_jk_684 = __shfl_sync(0xFFFFFFFF, l_ik_38, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_38, l_jk_684, s_row_1[24]);
        }
        float l_jk_685 = __shfl_sync(0xFFFFFFFF, l_ik_38, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_38, l_jk_685, s_row_1[25]);
        }
        float l_jk_686 = __shfl_sync(0xFFFFFFFF, l_ik_38, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_38, l_jk_686, s_row_1[26]);
        }
        float l_jk_687 = __shfl_sync(0xFFFFFFFF, l_ik_38, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_38, l_jk_687, s_row_1[27]);
        }
        float l_jk_688 = __shfl_sync(0xFFFFFFFF, l_ik_38, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_38, l_jk_688, s_row_1[28]);
        }
        float l_jk_689 = __shfl_sync(0xFFFFFFFF, l_ik_38, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_38, l_jk_689, s_row_1[29]);
        }
        float l_jk_690 = __shfl_sync(0xFFFFFFFF, l_ik_38, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_38, l_jk_690, s_row_1[30]);
        }
        float l_jk_691 = __shfl_sync(0xFFFFFFFF, l_ik_38, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_38, l_jk_691, s_row_1[31]);
        }
        float piv_39 = __shfl_sync(0xFFFFFFFF, s_row_1[7], 7);
        int valid_k_39 = ((piv_39 > 1e-14f && piv_39 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_271 = rsqrtf(piv_39);
        float inv_d_39 = ((valid_k_39 == 1) ? _rsqrt_271 : 0.0f);
        float l_ik_39 = ((lane >= 7 && lane < 32 && valid_k_39 == 1) ? s_row_1[7] * inv_d_39 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 7] = l_ik_39;
        }
        if (lane == 7) {
            red_smem[7] = inv_d_39;
        }
        float l_jk_692 = __shfl_sync(0xFFFFFFFF, l_ik_39, 8);
        if (lane >= 8 && lane < 32) {
            s_row_1[8] = __fmaf_rn(-l_ik_39, l_jk_692, s_row_1[8]);
        }
        float l_jk_693 = __shfl_sync(0xFFFFFFFF, l_ik_39, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_39, l_jk_693, s_row_1[9]);
        }
        float l_jk_694 = __shfl_sync(0xFFFFFFFF, l_ik_39, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_39, l_jk_694, s_row_1[10]);
        }
        float l_jk_695 = __shfl_sync(0xFFFFFFFF, l_ik_39, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_39, l_jk_695, s_row_1[11]);
        }
        float l_jk_696 = __shfl_sync(0xFFFFFFFF, l_ik_39, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_39, l_jk_696, s_row_1[12]);
        }
        float l_jk_697 = __shfl_sync(0xFFFFFFFF, l_ik_39, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_39, l_jk_697, s_row_1[13]);
        }
        float l_jk_698 = __shfl_sync(0xFFFFFFFF, l_ik_39, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_39, l_jk_698, s_row_1[14]);
        }
        float l_jk_699 = __shfl_sync(0xFFFFFFFF, l_ik_39, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_39, l_jk_699, s_row_1[15]);
        }
        float l_jk_700 = __shfl_sync(0xFFFFFFFF, l_ik_39, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_39, l_jk_700, s_row_1[16]);
        }
        float l_jk_701 = __shfl_sync(0xFFFFFFFF, l_ik_39, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_39, l_jk_701, s_row_1[17]);
        }
        float l_jk_702 = __shfl_sync(0xFFFFFFFF, l_ik_39, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_39, l_jk_702, s_row_1[18]);
        }
        float l_jk_703 = __shfl_sync(0xFFFFFFFF, l_ik_39, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_39, l_jk_703, s_row_1[19]);
        }
        float l_jk_704 = __shfl_sync(0xFFFFFFFF, l_ik_39, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_39, l_jk_704, s_row_1[20]);
        }
        float l_jk_705 = __shfl_sync(0xFFFFFFFF, l_ik_39, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_39, l_jk_705, s_row_1[21]);
        }
        float l_jk_706 = __shfl_sync(0xFFFFFFFF, l_ik_39, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_39, l_jk_706, s_row_1[22]);
        }
        float l_jk_707 = __shfl_sync(0xFFFFFFFF, l_ik_39, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_39, l_jk_707, s_row_1[23]);
        }
        float l_jk_708 = __shfl_sync(0xFFFFFFFF, l_ik_39, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_39, l_jk_708, s_row_1[24]);
        }
        float l_jk_709 = __shfl_sync(0xFFFFFFFF, l_ik_39, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_39, l_jk_709, s_row_1[25]);
        }
        float l_jk_710 = __shfl_sync(0xFFFFFFFF, l_ik_39, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_39, l_jk_710, s_row_1[26]);
        }
        float l_jk_711 = __shfl_sync(0xFFFFFFFF, l_ik_39, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_39, l_jk_711, s_row_1[27]);
        }
        float l_jk_712 = __shfl_sync(0xFFFFFFFF, l_ik_39, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_39, l_jk_712, s_row_1[28]);
        }
        float l_jk_713 = __shfl_sync(0xFFFFFFFF, l_ik_39, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_39, l_jk_713, s_row_1[29]);
        }
        float l_jk_714 = __shfl_sync(0xFFFFFFFF, l_ik_39, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_39, l_jk_714, s_row_1[30]);
        }
        float l_jk_715 = __shfl_sync(0xFFFFFFFF, l_ik_39, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_39, l_jk_715, s_row_1[31]);
        }
        float piv_40 = __shfl_sync(0xFFFFFFFF, s_row_1[8], 8);
        int valid_k_40 = ((piv_40 > 1e-14f && piv_40 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_272 = rsqrtf(piv_40);
        float inv_d_40 = ((valid_k_40 == 1) ? _rsqrt_272 : 0.0f);
        float l_ik_40 = ((lane >= 8 && lane < 32 && valid_k_40 == 1) ? s_row_1[8] * inv_d_40 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 8] = l_ik_40;
        }
        if (lane == 8) {
            red_smem[8] = inv_d_40;
        }
        float l_jk_716 = __shfl_sync(0xFFFFFFFF, l_ik_40, 9);
        if (lane >= 9 && lane < 32) {
            s_row_1[9] = __fmaf_rn(-l_ik_40, l_jk_716, s_row_1[9]);
        }
        float l_jk_717 = __shfl_sync(0xFFFFFFFF, l_ik_40, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_40, l_jk_717, s_row_1[10]);
        }
        float l_jk_718 = __shfl_sync(0xFFFFFFFF, l_ik_40, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_40, l_jk_718, s_row_1[11]);
        }
        float l_jk_719 = __shfl_sync(0xFFFFFFFF, l_ik_40, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_40, l_jk_719, s_row_1[12]);
        }
        float l_jk_720 = __shfl_sync(0xFFFFFFFF, l_ik_40, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_40, l_jk_720, s_row_1[13]);
        }
        float l_jk_721 = __shfl_sync(0xFFFFFFFF, l_ik_40, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_40, l_jk_721, s_row_1[14]);
        }
        float l_jk_722 = __shfl_sync(0xFFFFFFFF, l_ik_40, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_40, l_jk_722, s_row_1[15]);
        }
        float l_jk_723 = __shfl_sync(0xFFFFFFFF, l_ik_40, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_40, l_jk_723, s_row_1[16]);
        }
        float l_jk_724 = __shfl_sync(0xFFFFFFFF, l_ik_40, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_40, l_jk_724, s_row_1[17]);
        }
        float l_jk_725 = __shfl_sync(0xFFFFFFFF, l_ik_40, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_40, l_jk_725, s_row_1[18]);
        }
        float l_jk_726 = __shfl_sync(0xFFFFFFFF, l_ik_40, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_40, l_jk_726, s_row_1[19]);
        }
        float l_jk_727 = __shfl_sync(0xFFFFFFFF, l_ik_40, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_40, l_jk_727, s_row_1[20]);
        }
        float l_jk_728 = __shfl_sync(0xFFFFFFFF, l_ik_40, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_40, l_jk_728, s_row_1[21]);
        }
        float l_jk_729 = __shfl_sync(0xFFFFFFFF, l_ik_40, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_40, l_jk_729, s_row_1[22]);
        }
        float l_jk_730 = __shfl_sync(0xFFFFFFFF, l_ik_40, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_40, l_jk_730, s_row_1[23]);
        }
        float l_jk_731 = __shfl_sync(0xFFFFFFFF, l_ik_40, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_40, l_jk_731, s_row_1[24]);
        }
        float l_jk_732 = __shfl_sync(0xFFFFFFFF, l_ik_40, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_40, l_jk_732, s_row_1[25]);
        }
        float l_jk_733 = __shfl_sync(0xFFFFFFFF, l_ik_40, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_40, l_jk_733, s_row_1[26]);
        }
        float l_jk_734 = __shfl_sync(0xFFFFFFFF, l_ik_40, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_40, l_jk_734, s_row_1[27]);
        }
        float l_jk_735 = __shfl_sync(0xFFFFFFFF, l_ik_40, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_40, l_jk_735, s_row_1[28]);
        }
        float l_jk_736 = __shfl_sync(0xFFFFFFFF, l_ik_40, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_40, l_jk_736, s_row_1[29]);
        }
        float l_jk_737 = __shfl_sync(0xFFFFFFFF, l_ik_40, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_40, l_jk_737, s_row_1[30]);
        }
        float l_jk_738 = __shfl_sync(0xFFFFFFFF, l_ik_40, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_40, l_jk_738, s_row_1[31]);
        }
        float piv_41 = __shfl_sync(0xFFFFFFFF, s_row_1[9], 9);
        int valid_k_41 = ((piv_41 > 1e-14f && piv_41 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_273 = rsqrtf(piv_41);
        float inv_d_41 = ((valid_k_41 == 1) ? _rsqrt_273 : 0.0f);
        float l_ik_41 = ((lane >= 9 && lane < 32 && valid_k_41 == 1) ? s_row_1[9] * inv_d_41 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 9] = l_ik_41;
        }
        if (lane == 9) {
            red_smem[9] = inv_d_41;
        }
        float l_jk_739 = __shfl_sync(0xFFFFFFFF, l_ik_41, 10);
        if (lane >= 10 && lane < 32) {
            s_row_1[10] = __fmaf_rn(-l_ik_41, l_jk_739, s_row_1[10]);
        }
        float l_jk_740 = __shfl_sync(0xFFFFFFFF, l_ik_41, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_41, l_jk_740, s_row_1[11]);
        }
        float l_jk_741 = __shfl_sync(0xFFFFFFFF, l_ik_41, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_41, l_jk_741, s_row_1[12]);
        }
        float l_jk_742 = __shfl_sync(0xFFFFFFFF, l_ik_41, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_41, l_jk_742, s_row_1[13]);
        }
        float l_jk_743 = __shfl_sync(0xFFFFFFFF, l_ik_41, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_41, l_jk_743, s_row_1[14]);
        }
        float l_jk_744 = __shfl_sync(0xFFFFFFFF, l_ik_41, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_41, l_jk_744, s_row_1[15]);
        }
        float l_jk_745 = __shfl_sync(0xFFFFFFFF, l_ik_41, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_41, l_jk_745, s_row_1[16]);
        }
        float l_jk_746 = __shfl_sync(0xFFFFFFFF, l_ik_41, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_41, l_jk_746, s_row_1[17]);
        }
        float l_jk_747 = __shfl_sync(0xFFFFFFFF, l_ik_41, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_41, l_jk_747, s_row_1[18]);
        }
        float l_jk_748 = __shfl_sync(0xFFFFFFFF, l_ik_41, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_41, l_jk_748, s_row_1[19]);
        }
        float l_jk_749 = __shfl_sync(0xFFFFFFFF, l_ik_41, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_41, l_jk_749, s_row_1[20]);
        }
        float l_jk_750 = __shfl_sync(0xFFFFFFFF, l_ik_41, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_41, l_jk_750, s_row_1[21]);
        }
        float l_jk_751 = __shfl_sync(0xFFFFFFFF, l_ik_41, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_41, l_jk_751, s_row_1[22]);
        }
        float l_jk_752 = __shfl_sync(0xFFFFFFFF, l_ik_41, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_41, l_jk_752, s_row_1[23]);
        }
        float l_jk_753 = __shfl_sync(0xFFFFFFFF, l_ik_41, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_41, l_jk_753, s_row_1[24]);
        }
        float l_jk_754 = __shfl_sync(0xFFFFFFFF, l_ik_41, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_41, l_jk_754, s_row_1[25]);
        }
        float l_jk_755 = __shfl_sync(0xFFFFFFFF, l_ik_41, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_41, l_jk_755, s_row_1[26]);
        }
        float l_jk_756 = __shfl_sync(0xFFFFFFFF, l_ik_41, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_41, l_jk_756, s_row_1[27]);
        }
        float l_jk_757 = __shfl_sync(0xFFFFFFFF, l_ik_41, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_41, l_jk_757, s_row_1[28]);
        }
        float l_jk_758 = __shfl_sync(0xFFFFFFFF, l_ik_41, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_41, l_jk_758, s_row_1[29]);
        }
        float l_jk_759 = __shfl_sync(0xFFFFFFFF, l_ik_41, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_41, l_jk_759, s_row_1[30]);
        }
        float l_jk_760 = __shfl_sync(0xFFFFFFFF, l_ik_41, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_41, l_jk_760, s_row_1[31]);
        }
        float piv_42 = __shfl_sync(0xFFFFFFFF, s_row_1[10], 10);
        int valid_k_42 = ((piv_42 > 1e-14f && piv_42 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_274 = rsqrtf(piv_42);
        float inv_d_42 = ((valid_k_42 == 1) ? _rsqrt_274 : 0.0f);
        float l_ik_42 = ((lane >= 10 && lane < 32 && valid_k_42 == 1) ? s_row_1[10] * inv_d_42 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 10] = l_ik_42;
        }
        if (lane == 10) {
            red_smem[10] = inv_d_42;
        }
        float l_jk_761 = __shfl_sync(0xFFFFFFFF, l_ik_42, 11);
        if (lane >= 11 && lane < 32) {
            s_row_1[11] = __fmaf_rn(-l_ik_42, l_jk_761, s_row_1[11]);
        }
        float l_jk_762 = __shfl_sync(0xFFFFFFFF, l_ik_42, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_42, l_jk_762, s_row_1[12]);
        }
        float l_jk_763 = __shfl_sync(0xFFFFFFFF, l_ik_42, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_42, l_jk_763, s_row_1[13]);
        }
        float l_jk_764 = __shfl_sync(0xFFFFFFFF, l_ik_42, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_42, l_jk_764, s_row_1[14]);
        }
        float l_jk_765 = __shfl_sync(0xFFFFFFFF, l_ik_42, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_42, l_jk_765, s_row_1[15]);
        }
        float l_jk_766 = __shfl_sync(0xFFFFFFFF, l_ik_42, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_42, l_jk_766, s_row_1[16]);
        }
        float l_jk_767 = __shfl_sync(0xFFFFFFFF, l_ik_42, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_42, l_jk_767, s_row_1[17]);
        }
        float l_jk_768 = __shfl_sync(0xFFFFFFFF, l_ik_42, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_42, l_jk_768, s_row_1[18]);
        }
        float l_jk_769 = __shfl_sync(0xFFFFFFFF, l_ik_42, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_42, l_jk_769, s_row_1[19]);
        }
        float l_jk_770 = __shfl_sync(0xFFFFFFFF, l_ik_42, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_42, l_jk_770, s_row_1[20]);
        }
        float l_jk_771 = __shfl_sync(0xFFFFFFFF, l_ik_42, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_42, l_jk_771, s_row_1[21]);
        }
        float l_jk_772 = __shfl_sync(0xFFFFFFFF, l_ik_42, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_42, l_jk_772, s_row_1[22]);
        }
        float l_jk_773 = __shfl_sync(0xFFFFFFFF, l_ik_42, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_42, l_jk_773, s_row_1[23]);
        }
        float l_jk_774 = __shfl_sync(0xFFFFFFFF, l_ik_42, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_42, l_jk_774, s_row_1[24]);
        }
        float l_jk_775 = __shfl_sync(0xFFFFFFFF, l_ik_42, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_42, l_jk_775, s_row_1[25]);
        }
        float l_jk_776 = __shfl_sync(0xFFFFFFFF, l_ik_42, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_42, l_jk_776, s_row_1[26]);
        }
        float l_jk_777 = __shfl_sync(0xFFFFFFFF, l_ik_42, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_42, l_jk_777, s_row_1[27]);
        }
        float l_jk_778 = __shfl_sync(0xFFFFFFFF, l_ik_42, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_42, l_jk_778, s_row_1[28]);
        }
        float l_jk_779 = __shfl_sync(0xFFFFFFFF, l_ik_42, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_42, l_jk_779, s_row_1[29]);
        }
        float l_jk_780 = __shfl_sync(0xFFFFFFFF, l_ik_42, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_42, l_jk_780, s_row_1[30]);
        }
        float l_jk_781 = __shfl_sync(0xFFFFFFFF, l_ik_42, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_42, l_jk_781, s_row_1[31]);
        }
        float piv_43 = __shfl_sync(0xFFFFFFFF, s_row_1[11], 11);
        int valid_k_43 = ((piv_43 > 1e-14f && piv_43 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_275 = rsqrtf(piv_43);
        float inv_d_43 = ((valid_k_43 == 1) ? _rsqrt_275 : 0.0f);
        float l_ik_43 = ((lane >= 11 && lane < 32 && valid_k_43 == 1) ? s_row_1[11] * inv_d_43 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 11] = l_ik_43;
        }
        if (lane == 11) {
            red_smem[11] = inv_d_43;
        }
        float l_jk_782 = __shfl_sync(0xFFFFFFFF, l_ik_43, 12);
        if (lane >= 12 && lane < 32) {
            s_row_1[12] = __fmaf_rn(-l_ik_43, l_jk_782, s_row_1[12]);
        }
        float l_jk_783 = __shfl_sync(0xFFFFFFFF, l_ik_43, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_43, l_jk_783, s_row_1[13]);
        }
        float l_jk_784 = __shfl_sync(0xFFFFFFFF, l_ik_43, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_43, l_jk_784, s_row_1[14]);
        }
        float l_jk_785 = __shfl_sync(0xFFFFFFFF, l_ik_43, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_43, l_jk_785, s_row_1[15]);
        }
        float l_jk_786 = __shfl_sync(0xFFFFFFFF, l_ik_43, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_43, l_jk_786, s_row_1[16]);
        }
        float l_jk_787 = __shfl_sync(0xFFFFFFFF, l_ik_43, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_43, l_jk_787, s_row_1[17]);
        }
        float l_jk_788 = __shfl_sync(0xFFFFFFFF, l_ik_43, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_43, l_jk_788, s_row_1[18]);
        }
        float l_jk_789 = __shfl_sync(0xFFFFFFFF, l_ik_43, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_43, l_jk_789, s_row_1[19]);
        }
        float l_jk_790 = __shfl_sync(0xFFFFFFFF, l_ik_43, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_43, l_jk_790, s_row_1[20]);
        }
        float l_jk_791 = __shfl_sync(0xFFFFFFFF, l_ik_43, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_43, l_jk_791, s_row_1[21]);
        }
        float l_jk_792 = __shfl_sync(0xFFFFFFFF, l_ik_43, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_43, l_jk_792, s_row_1[22]);
        }
        float l_jk_793 = __shfl_sync(0xFFFFFFFF, l_ik_43, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_43, l_jk_793, s_row_1[23]);
        }
        float l_jk_794 = __shfl_sync(0xFFFFFFFF, l_ik_43, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_43, l_jk_794, s_row_1[24]);
        }
        float l_jk_795 = __shfl_sync(0xFFFFFFFF, l_ik_43, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_43, l_jk_795, s_row_1[25]);
        }
        float l_jk_796 = __shfl_sync(0xFFFFFFFF, l_ik_43, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_43, l_jk_796, s_row_1[26]);
        }
        float l_jk_797 = __shfl_sync(0xFFFFFFFF, l_ik_43, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_43, l_jk_797, s_row_1[27]);
        }
        float l_jk_798 = __shfl_sync(0xFFFFFFFF, l_ik_43, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_43, l_jk_798, s_row_1[28]);
        }
        float l_jk_799 = __shfl_sync(0xFFFFFFFF, l_ik_43, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_43, l_jk_799, s_row_1[29]);
        }
        float l_jk_800 = __shfl_sync(0xFFFFFFFF, l_ik_43, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_43, l_jk_800, s_row_1[30]);
        }
        float l_jk_801 = __shfl_sync(0xFFFFFFFF, l_ik_43, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_43, l_jk_801, s_row_1[31]);
        }
        float piv_44 = __shfl_sync(0xFFFFFFFF, s_row_1[12], 12);
        int valid_k_44 = ((piv_44 > 1e-14f && piv_44 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_276 = rsqrtf(piv_44);
        float inv_d_44 = ((valid_k_44 == 1) ? _rsqrt_276 : 0.0f);
        float l_ik_44 = ((lane >= 12 && lane < 32 && valid_k_44 == 1) ? s_row_1[12] * inv_d_44 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 12] = l_ik_44;
        }
        if (lane == 12) {
            red_smem[12] = inv_d_44;
        }
        float l_jk_802 = __shfl_sync(0xFFFFFFFF, l_ik_44, 13);
        if (lane >= 13 && lane < 32) {
            s_row_1[13] = __fmaf_rn(-l_ik_44, l_jk_802, s_row_1[13]);
        }
        float l_jk_803 = __shfl_sync(0xFFFFFFFF, l_ik_44, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_44, l_jk_803, s_row_1[14]);
        }
        float l_jk_804 = __shfl_sync(0xFFFFFFFF, l_ik_44, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_44, l_jk_804, s_row_1[15]);
        }
        float l_jk_805 = __shfl_sync(0xFFFFFFFF, l_ik_44, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_44, l_jk_805, s_row_1[16]);
        }
        float l_jk_806 = __shfl_sync(0xFFFFFFFF, l_ik_44, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_44, l_jk_806, s_row_1[17]);
        }
        float l_jk_807 = __shfl_sync(0xFFFFFFFF, l_ik_44, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_44, l_jk_807, s_row_1[18]);
        }
        float l_jk_808 = __shfl_sync(0xFFFFFFFF, l_ik_44, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_44, l_jk_808, s_row_1[19]);
        }
        float l_jk_809 = __shfl_sync(0xFFFFFFFF, l_ik_44, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_44, l_jk_809, s_row_1[20]);
        }
        float l_jk_810 = __shfl_sync(0xFFFFFFFF, l_ik_44, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_44, l_jk_810, s_row_1[21]);
        }
        float l_jk_811 = __shfl_sync(0xFFFFFFFF, l_ik_44, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_44, l_jk_811, s_row_1[22]);
        }
        float l_jk_812 = __shfl_sync(0xFFFFFFFF, l_ik_44, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_44, l_jk_812, s_row_1[23]);
        }
        float l_jk_813 = __shfl_sync(0xFFFFFFFF, l_ik_44, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_44, l_jk_813, s_row_1[24]);
        }
        float l_jk_814 = __shfl_sync(0xFFFFFFFF, l_ik_44, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_44, l_jk_814, s_row_1[25]);
        }
        float l_jk_815 = __shfl_sync(0xFFFFFFFF, l_ik_44, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_44, l_jk_815, s_row_1[26]);
        }
        float l_jk_816 = __shfl_sync(0xFFFFFFFF, l_ik_44, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_44, l_jk_816, s_row_1[27]);
        }
        float l_jk_817 = __shfl_sync(0xFFFFFFFF, l_ik_44, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_44, l_jk_817, s_row_1[28]);
        }
        float l_jk_818 = __shfl_sync(0xFFFFFFFF, l_ik_44, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_44, l_jk_818, s_row_1[29]);
        }
        float l_jk_819 = __shfl_sync(0xFFFFFFFF, l_ik_44, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_44, l_jk_819, s_row_1[30]);
        }
        float l_jk_820 = __shfl_sync(0xFFFFFFFF, l_ik_44, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_44, l_jk_820, s_row_1[31]);
        }
        float piv_45 = __shfl_sync(0xFFFFFFFF, s_row_1[13], 13);
        int valid_k_45 = ((piv_45 > 1e-14f && piv_45 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_277 = rsqrtf(piv_45);
        float inv_d_45 = ((valid_k_45 == 1) ? _rsqrt_277 : 0.0f);
        float l_ik_45 = ((lane >= 13 && lane < 32 && valid_k_45 == 1) ? s_row_1[13] * inv_d_45 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 13] = l_ik_45;
        }
        if (lane == 13) {
            red_smem[13] = inv_d_45;
        }
        float l_jk_821 = __shfl_sync(0xFFFFFFFF, l_ik_45, 14);
        if (lane >= 14 && lane < 32) {
            s_row_1[14] = __fmaf_rn(-l_ik_45, l_jk_821, s_row_1[14]);
        }
        float l_jk_822 = __shfl_sync(0xFFFFFFFF, l_ik_45, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_45, l_jk_822, s_row_1[15]);
        }
        float l_jk_823 = __shfl_sync(0xFFFFFFFF, l_ik_45, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_45, l_jk_823, s_row_1[16]);
        }
        float l_jk_824 = __shfl_sync(0xFFFFFFFF, l_ik_45, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_45, l_jk_824, s_row_1[17]);
        }
        float l_jk_825 = __shfl_sync(0xFFFFFFFF, l_ik_45, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_45, l_jk_825, s_row_1[18]);
        }
        float l_jk_826 = __shfl_sync(0xFFFFFFFF, l_ik_45, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_45, l_jk_826, s_row_1[19]);
        }
        float l_jk_827 = __shfl_sync(0xFFFFFFFF, l_ik_45, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_45, l_jk_827, s_row_1[20]);
        }
        float l_jk_828 = __shfl_sync(0xFFFFFFFF, l_ik_45, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_45, l_jk_828, s_row_1[21]);
        }
        float l_jk_829 = __shfl_sync(0xFFFFFFFF, l_ik_45, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_45, l_jk_829, s_row_1[22]);
        }
        float l_jk_830 = __shfl_sync(0xFFFFFFFF, l_ik_45, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_45, l_jk_830, s_row_1[23]);
        }
        float l_jk_831 = __shfl_sync(0xFFFFFFFF, l_ik_45, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_45, l_jk_831, s_row_1[24]);
        }
        float l_jk_832 = __shfl_sync(0xFFFFFFFF, l_ik_45, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_45, l_jk_832, s_row_1[25]);
        }
        float l_jk_833 = __shfl_sync(0xFFFFFFFF, l_ik_45, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_45, l_jk_833, s_row_1[26]);
        }
        float l_jk_834 = __shfl_sync(0xFFFFFFFF, l_ik_45, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_45, l_jk_834, s_row_1[27]);
        }
        float l_jk_835 = __shfl_sync(0xFFFFFFFF, l_ik_45, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_45, l_jk_835, s_row_1[28]);
        }
        float l_jk_836 = __shfl_sync(0xFFFFFFFF, l_ik_45, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_45, l_jk_836, s_row_1[29]);
        }
        float l_jk_837 = __shfl_sync(0xFFFFFFFF, l_ik_45, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_45, l_jk_837, s_row_1[30]);
        }
        float l_jk_838 = __shfl_sync(0xFFFFFFFF, l_ik_45, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_45, l_jk_838, s_row_1[31]);
        }
        float piv_46 = __shfl_sync(0xFFFFFFFF, s_row_1[14], 14);
        int valid_k_46 = ((piv_46 > 1e-14f && piv_46 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_278 = rsqrtf(piv_46);
        float inv_d_46 = ((valid_k_46 == 1) ? _rsqrt_278 : 0.0f);
        float l_ik_46 = ((lane >= 14 && lane < 32 && valid_k_46 == 1) ? s_row_1[14] * inv_d_46 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 14] = l_ik_46;
        }
        if (lane == 14) {
            red_smem[14] = inv_d_46;
        }
        float l_jk_839 = __shfl_sync(0xFFFFFFFF, l_ik_46, 15);
        if (lane >= 15 && lane < 32) {
            s_row_1[15] = __fmaf_rn(-l_ik_46, l_jk_839, s_row_1[15]);
        }
        float l_jk_840 = __shfl_sync(0xFFFFFFFF, l_ik_46, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_46, l_jk_840, s_row_1[16]);
        }
        float l_jk_841 = __shfl_sync(0xFFFFFFFF, l_ik_46, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_46, l_jk_841, s_row_1[17]);
        }
        float l_jk_842 = __shfl_sync(0xFFFFFFFF, l_ik_46, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_46, l_jk_842, s_row_1[18]);
        }
        float l_jk_843 = __shfl_sync(0xFFFFFFFF, l_ik_46, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_46, l_jk_843, s_row_1[19]);
        }
        float l_jk_844 = __shfl_sync(0xFFFFFFFF, l_ik_46, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_46, l_jk_844, s_row_1[20]);
        }
        float l_jk_845 = __shfl_sync(0xFFFFFFFF, l_ik_46, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_46, l_jk_845, s_row_1[21]);
        }
        float l_jk_846 = __shfl_sync(0xFFFFFFFF, l_ik_46, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_46, l_jk_846, s_row_1[22]);
        }
        float l_jk_847 = __shfl_sync(0xFFFFFFFF, l_ik_46, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_46, l_jk_847, s_row_1[23]);
        }
        float l_jk_848 = __shfl_sync(0xFFFFFFFF, l_ik_46, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_46, l_jk_848, s_row_1[24]);
        }
        float l_jk_849 = __shfl_sync(0xFFFFFFFF, l_ik_46, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_46, l_jk_849, s_row_1[25]);
        }
        float l_jk_850 = __shfl_sync(0xFFFFFFFF, l_ik_46, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_46, l_jk_850, s_row_1[26]);
        }
        float l_jk_851 = __shfl_sync(0xFFFFFFFF, l_ik_46, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_46, l_jk_851, s_row_1[27]);
        }
        float l_jk_852 = __shfl_sync(0xFFFFFFFF, l_ik_46, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_46, l_jk_852, s_row_1[28]);
        }
        float l_jk_853 = __shfl_sync(0xFFFFFFFF, l_ik_46, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_46, l_jk_853, s_row_1[29]);
        }
        float l_jk_854 = __shfl_sync(0xFFFFFFFF, l_ik_46, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_46, l_jk_854, s_row_1[30]);
        }
        float l_jk_855 = __shfl_sync(0xFFFFFFFF, l_ik_46, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_46, l_jk_855, s_row_1[31]);
        }
        float piv_47 = __shfl_sync(0xFFFFFFFF, s_row_1[15], 15);
        int valid_k_47 = ((piv_47 > 1e-14f && piv_47 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_279 = rsqrtf(piv_47);
        float inv_d_47 = ((valid_k_47 == 1) ? _rsqrt_279 : 0.0f);
        float l_ik_47 = ((lane >= 15 && lane < 32 && valid_k_47 == 1) ? s_row_1[15] * inv_d_47 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 15] = l_ik_47;
        }
        if (lane == 15) {
            red_smem[15] = inv_d_47;
        }
        float l_jk_856 = __shfl_sync(0xFFFFFFFF, l_ik_47, 16);
        if (lane >= 16 && lane < 32) {
            s_row_1[16] = __fmaf_rn(-l_ik_47, l_jk_856, s_row_1[16]);
        }
        float l_jk_857 = __shfl_sync(0xFFFFFFFF, l_ik_47, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_47, l_jk_857, s_row_1[17]);
        }
        float l_jk_858 = __shfl_sync(0xFFFFFFFF, l_ik_47, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_47, l_jk_858, s_row_1[18]);
        }
        float l_jk_859 = __shfl_sync(0xFFFFFFFF, l_ik_47, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_47, l_jk_859, s_row_1[19]);
        }
        float l_jk_860 = __shfl_sync(0xFFFFFFFF, l_ik_47, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_47, l_jk_860, s_row_1[20]);
        }
        float l_jk_861 = __shfl_sync(0xFFFFFFFF, l_ik_47, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_47, l_jk_861, s_row_1[21]);
        }
        float l_jk_862 = __shfl_sync(0xFFFFFFFF, l_ik_47, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_47, l_jk_862, s_row_1[22]);
        }
        float l_jk_863 = __shfl_sync(0xFFFFFFFF, l_ik_47, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_47, l_jk_863, s_row_1[23]);
        }
        float l_jk_864 = __shfl_sync(0xFFFFFFFF, l_ik_47, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_47, l_jk_864, s_row_1[24]);
        }
        float l_jk_865 = __shfl_sync(0xFFFFFFFF, l_ik_47, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_47, l_jk_865, s_row_1[25]);
        }
        float l_jk_866 = __shfl_sync(0xFFFFFFFF, l_ik_47, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_47, l_jk_866, s_row_1[26]);
        }
        float l_jk_867 = __shfl_sync(0xFFFFFFFF, l_ik_47, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_47, l_jk_867, s_row_1[27]);
        }
        float l_jk_868 = __shfl_sync(0xFFFFFFFF, l_ik_47, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_47, l_jk_868, s_row_1[28]);
        }
        float l_jk_869 = __shfl_sync(0xFFFFFFFF, l_ik_47, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_47, l_jk_869, s_row_1[29]);
        }
        float l_jk_870 = __shfl_sync(0xFFFFFFFF, l_ik_47, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_47, l_jk_870, s_row_1[30]);
        }
        float l_jk_871 = __shfl_sync(0xFFFFFFFF, l_ik_47, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_47, l_jk_871, s_row_1[31]);
        }
        float piv_48 = __shfl_sync(0xFFFFFFFF, s_row_1[16], 16);
        int valid_k_48 = ((piv_48 > 1e-14f && piv_48 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_280 = rsqrtf(piv_48);
        float inv_d_48 = ((valid_k_48 == 1) ? _rsqrt_280 : 0.0f);
        float l_ik_48 = ((lane >= 16 && lane < 32 && valid_k_48 == 1) ? s_row_1[16] * inv_d_48 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 16] = l_ik_48;
        }
        if (lane == 16) {
            red_smem[16] = inv_d_48;
        }
        float l_jk_872 = __shfl_sync(0xFFFFFFFF, l_ik_48, 17);
        if (lane >= 17 && lane < 32) {
            s_row_1[17] = __fmaf_rn(-l_ik_48, l_jk_872, s_row_1[17]);
        }
        float l_jk_873 = __shfl_sync(0xFFFFFFFF, l_ik_48, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_48, l_jk_873, s_row_1[18]);
        }
        float l_jk_874 = __shfl_sync(0xFFFFFFFF, l_ik_48, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_48, l_jk_874, s_row_1[19]);
        }
        float l_jk_875 = __shfl_sync(0xFFFFFFFF, l_ik_48, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_48, l_jk_875, s_row_1[20]);
        }
        float l_jk_876 = __shfl_sync(0xFFFFFFFF, l_ik_48, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_48, l_jk_876, s_row_1[21]);
        }
        float l_jk_877 = __shfl_sync(0xFFFFFFFF, l_ik_48, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_48, l_jk_877, s_row_1[22]);
        }
        float l_jk_878 = __shfl_sync(0xFFFFFFFF, l_ik_48, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_48, l_jk_878, s_row_1[23]);
        }
        float l_jk_879 = __shfl_sync(0xFFFFFFFF, l_ik_48, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_48, l_jk_879, s_row_1[24]);
        }
        float l_jk_880 = __shfl_sync(0xFFFFFFFF, l_ik_48, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_48, l_jk_880, s_row_1[25]);
        }
        float l_jk_881 = __shfl_sync(0xFFFFFFFF, l_ik_48, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_48, l_jk_881, s_row_1[26]);
        }
        float l_jk_882 = __shfl_sync(0xFFFFFFFF, l_ik_48, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_48, l_jk_882, s_row_1[27]);
        }
        float l_jk_883 = __shfl_sync(0xFFFFFFFF, l_ik_48, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_48, l_jk_883, s_row_1[28]);
        }
        float l_jk_884 = __shfl_sync(0xFFFFFFFF, l_ik_48, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_48, l_jk_884, s_row_1[29]);
        }
        float l_jk_885 = __shfl_sync(0xFFFFFFFF, l_ik_48, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_48, l_jk_885, s_row_1[30]);
        }
        float l_jk_886 = __shfl_sync(0xFFFFFFFF, l_ik_48, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_48, l_jk_886, s_row_1[31]);
        }
        float piv_49 = __shfl_sync(0xFFFFFFFF, s_row_1[17], 17);
        int valid_k_49 = ((piv_49 > 1e-14f && piv_49 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_281 = rsqrtf(piv_49);
        float inv_d_49 = ((valid_k_49 == 1) ? _rsqrt_281 : 0.0f);
        float l_ik_49 = ((lane >= 17 && lane < 32 && valid_k_49 == 1) ? s_row_1[17] * inv_d_49 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 17] = l_ik_49;
        }
        if (lane == 17) {
            red_smem[17] = inv_d_49;
        }
        float l_jk_887 = __shfl_sync(0xFFFFFFFF, l_ik_49, 18);
        if (lane >= 18 && lane < 32) {
            s_row_1[18] = __fmaf_rn(-l_ik_49, l_jk_887, s_row_1[18]);
        }
        float l_jk_888 = __shfl_sync(0xFFFFFFFF, l_ik_49, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_49, l_jk_888, s_row_1[19]);
        }
        float l_jk_889 = __shfl_sync(0xFFFFFFFF, l_ik_49, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_49, l_jk_889, s_row_1[20]);
        }
        float l_jk_890 = __shfl_sync(0xFFFFFFFF, l_ik_49, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_49, l_jk_890, s_row_1[21]);
        }
        float l_jk_891 = __shfl_sync(0xFFFFFFFF, l_ik_49, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_49, l_jk_891, s_row_1[22]);
        }
        float l_jk_892 = __shfl_sync(0xFFFFFFFF, l_ik_49, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_49, l_jk_892, s_row_1[23]);
        }
        float l_jk_893 = __shfl_sync(0xFFFFFFFF, l_ik_49, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_49, l_jk_893, s_row_1[24]);
        }
        float l_jk_894 = __shfl_sync(0xFFFFFFFF, l_ik_49, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_49, l_jk_894, s_row_1[25]);
        }
        float l_jk_895 = __shfl_sync(0xFFFFFFFF, l_ik_49, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_49, l_jk_895, s_row_1[26]);
        }
        float l_jk_896 = __shfl_sync(0xFFFFFFFF, l_ik_49, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_49, l_jk_896, s_row_1[27]);
        }
        float l_jk_897 = __shfl_sync(0xFFFFFFFF, l_ik_49, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_49, l_jk_897, s_row_1[28]);
        }
        float l_jk_898 = __shfl_sync(0xFFFFFFFF, l_ik_49, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_49, l_jk_898, s_row_1[29]);
        }
        float l_jk_899 = __shfl_sync(0xFFFFFFFF, l_ik_49, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_49, l_jk_899, s_row_1[30]);
        }
        float l_jk_900 = __shfl_sync(0xFFFFFFFF, l_ik_49, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_49, l_jk_900, s_row_1[31]);
        }
        float piv_50 = __shfl_sync(0xFFFFFFFF, s_row_1[18], 18);
        int valid_k_50 = ((piv_50 > 1e-14f && piv_50 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_282 = rsqrtf(piv_50);
        float inv_d_50 = ((valid_k_50 == 1) ? _rsqrt_282 : 0.0f);
        float l_ik_50 = ((lane >= 18 && lane < 32 && valid_k_50 == 1) ? s_row_1[18] * inv_d_50 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 18] = l_ik_50;
        }
        if (lane == 18) {
            red_smem[18] = inv_d_50;
        }
        float l_jk_901 = __shfl_sync(0xFFFFFFFF, l_ik_50, 19);
        if (lane >= 19 && lane < 32) {
            s_row_1[19] = __fmaf_rn(-l_ik_50, l_jk_901, s_row_1[19]);
        }
        float l_jk_902 = __shfl_sync(0xFFFFFFFF, l_ik_50, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_50, l_jk_902, s_row_1[20]);
        }
        float l_jk_903 = __shfl_sync(0xFFFFFFFF, l_ik_50, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_50, l_jk_903, s_row_1[21]);
        }
        float l_jk_904 = __shfl_sync(0xFFFFFFFF, l_ik_50, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_50, l_jk_904, s_row_1[22]);
        }
        float l_jk_905 = __shfl_sync(0xFFFFFFFF, l_ik_50, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_50, l_jk_905, s_row_1[23]);
        }
        float l_jk_906 = __shfl_sync(0xFFFFFFFF, l_ik_50, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_50, l_jk_906, s_row_1[24]);
        }
        float l_jk_907 = __shfl_sync(0xFFFFFFFF, l_ik_50, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_50, l_jk_907, s_row_1[25]);
        }
        float l_jk_908 = __shfl_sync(0xFFFFFFFF, l_ik_50, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_50, l_jk_908, s_row_1[26]);
        }
        float l_jk_909 = __shfl_sync(0xFFFFFFFF, l_ik_50, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_50, l_jk_909, s_row_1[27]);
        }
        float l_jk_910 = __shfl_sync(0xFFFFFFFF, l_ik_50, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_50, l_jk_910, s_row_1[28]);
        }
        float l_jk_911 = __shfl_sync(0xFFFFFFFF, l_ik_50, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_50, l_jk_911, s_row_1[29]);
        }
        float l_jk_912 = __shfl_sync(0xFFFFFFFF, l_ik_50, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_50, l_jk_912, s_row_1[30]);
        }
        float l_jk_913 = __shfl_sync(0xFFFFFFFF, l_ik_50, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_50, l_jk_913, s_row_1[31]);
        }
        float piv_51 = __shfl_sync(0xFFFFFFFF, s_row_1[19], 19);
        int valid_k_51 = ((piv_51 > 1e-14f && piv_51 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_283 = rsqrtf(piv_51);
        float inv_d_51 = ((valid_k_51 == 1) ? _rsqrt_283 : 0.0f);
        float l_ik_51 = ((lane >= 19 && lane < 32 && valid_k_51 == 1) ? s_row_1[19] * inv_d_51 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 19] = l_ik_51;
        }
        if (lane == 19) {
            red_smem[19] = inv_d_51;
        }
        float l_jk_914 = __shfl_sync(0xFFFFFFFF, l_ik_51, 20);
        if (lane >= 20 && lane < 32) {
            s_row_1[20] = __fmaf_rn(-l_ik_51, l_jk_914, s_row_1[20]);
        }
        float l_jk_915 = __shfl_sync(0xFFFFFFFF, l_ik_51, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_51, l_jk_915, s_row_1[21]);
        }
        float l_jk_916 = __shfl_sync(0xFFFFFFFF, l_ik_51, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_51, l_jk_916, s_row_1[22]);
        }
        float l_jk_917 = __shfl_sync(0xFFFFFFFF, l_ik_51, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_51, l_jk_917, s_row_1[23]);
        }
        float l_jk_918 = __shfl_sync(0xFFFFFFFF, l_ik_51, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_51, l_jk_918, s_row_1[24]);
        }
        float l_jk_919 = __shfl_sync(0xFFFFFFFF, l_ik_51, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_51, l_jk_919, s_row_1[25]);
        }
        float l_jk_920 = __shfl_sync(0xFFFFFFFF, l_ik_51, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_51, l_jk_920, s_row_1[26]);
        }
        float l_jk_921 = __shfl_sync(0xFFFFFFFF, l_ik_51, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_51, l_jk_921, s_row_1[27]);
        }
        float l_jk_922 = __shfl_sync(0xFFFFFFFF, l_ik_51, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_51, l_jk_922, s_row_1[28]);
        }
        float l_jk_923 = __shfl_sync(0xFFFFFFFF, l_ik_51, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_51, l_jk_923, s_row_1[29]);
        }
        float l_jk_924 = __shfl_sync(0xFFFFFFFF, l_ik_51, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_51, l_jk_924, s_row_1[30]);
        }
        float l_jk_925 = __shfl_sync(0xFFFFFFFF, l_ik_51, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_51, l_jk_925, s_row_1[31]);
        }
        float piv_52 = __shfl_sync(0xFFFFFFFF, s_row_1[20], 20);
        int valid_k_52 = ((piv_52 > 1e-14f && piv_52 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_284 = rsqrtf(piv_52);
        float inv_d_52 = ((valid_k_52 == 1) ? _rsqrt_284 : 0.0f);
        float l_ik_52 = ((lane >= 20 && lane < 32 && valid_k_52 == 1) ? s_row_1[20] * inv_d_52 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 20] = l_ik_52;
        }
        if (lane == 20) {
            red_smem[20] = inv_d_52;
        }
        float l_jk_926 = __shfl_sync(0xFFFFFFFF, l_ik_52, 21);
        if (lane >= 21 && lane < 32) {
            s_row_1[21] = __fmaf_rn(-l_ik_52, l_jk_926, s_row_1[21]);
        }
        float l_jk_927 = __shfl_sync(0xFFFFFFFF, l_ik_52, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_52, l_jk_927, s_row_1[22]);
        }
        float l_jk_928 = __shfl_sync(0xFFFFFFFF, l_ik_52, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_52, l_jk_928, s_row_1[23]);
        }
        float l_jk_929 = __shfl_sync(0xFFFFFFFF, l_ik_52, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_52, l_jk_929, s_row_1[24]);
        }
        float l_jk_930 = __shfl_sync(0xFFFFFFFF, l_ik_52, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_52, l_jk_930, s_row_1[25]);
        }
        float l_jk_931 = __shfl_sync(0xFFFFFFFF, l_ik_52, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_52, l_jk_931, s_row_1[26]);
        }
        float l_jk_932 = __shfl_sync(0xFFFFFFFF, l_ik_52, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_52, l_jk_932, s_row_1[27]);
        }
        float l_jk_933 = __shfl_sync(0xFFFFFFFF, l_ik_52, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_52, l_jk_933, s_row_1[28]);
        }
        float l_jk_934 = __shfl_sync(0xFFFFFFFF, l_ik_52, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_52, l_jk_934, s_row_1[29]);
        }
        float l_jk_935 = __shfl_sync(0xFFFFFFFF, l_ik_52, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_52, l_jk_935, s_row_1[30]);
        }
        float l_jk_936 = __shfl_sync(0xFFFFFFFF, l_ik_52, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_52, l_jk_936, s_row_1[31]);
        }
        float piv_53 = __shfl_sync(0xFFFFFFFF, s_row_1[21], 21);
        int valid_k_53 = ((piv_53 > 1e-14f && piv_53 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_285 = rsqrtf(piv_53);
        float inv_d_53 = ((valid_k_53 == 1) ? _rsqrt_285 : 0.0f);
        float l_ik_53 = ((lane >= 21 && lane < 32 && valid_k_53 == 1) ? s_row_1[21] * inv_d_53 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 21] = l_ik_53;
        }
        if (lane == 21) {
            red_smem[21] = inv_d_53;
        }
        float l_jk_937 = __shfl_sync(0xFFFFFFFF, l_ik_53, 22);
        if (lane >= 22 && lane < 32) {
            s_row_1[22] = __fmaf_rn(-l_ik_53, l_jk_937, s_row_1[22]);
        }
        float l_jk_938 = __shfl_sync(0xFFFFFFFF, l_ik_53, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_53, l_jk_938, s_row_1[23]);
        }
        float l_jk_939 = __shfl_sync(0xFFFFFFFF, l_ik_53, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_53, l_jk_939, s_row_1[24]);
        }
        float l_jk_940 = __shfl_sync(0xFFFFFFFF, l_ik_53, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_53, l_jk_940, s_row_1[25]);
        }
        float l_jk_941 = __shfl_sync(0xFFFFFFFF, l_ik_53, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_53, l_jk_941, s_row_1[26]);
        }
        float l_jk_942 = __shfl_sync(0xFFFFFFFF, l_ik_53, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_53, l_jk_942, s_row_1[27]);
        }
        float l_jk_943 = __shfl_sync(0xFFFFFFFF, l_ik_53, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_53, l_jk_943, s_row_1[28]);
        }
        float l_jk_944 = __shfl_sync(0xFFFFFFFF, l_ik_53, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_53, l_jk_944, s_row_1[29]);
        }
        float l_jk_945 = __shfl_sync(0xFFFFFFFF, l_ik_53, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_53, l_jk_945, s_row_1[30]);
        }
        float l_jk_946 = __shfl_sync(0xFFFFFFFF, l_ik_53, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_53, l_jk_946, s_row_1[31]);
        }
        float piv_54 = __shfl_sync(0xFFFFFFFF, s_row_1[22], 22);
        int valid_k_54 = ((piv_54 > 1e-14f && piv_54 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_286 = rsqrtf(piv_54);
        float inv_d_54 = ((valid_k_54 == 1) ? _rsqrt_286 : 0.0f);
        float l_ik_54 = ((lane >= 22 && lane < 32 && valid_k_54 == 1) ? s_row_1[22] * inv_d_54 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 22] = l_ik_54;
        }
        if (lane == 22) {
            red_smem[22] = inv_d_54;
        }
        float l_jk_947 = __shfl_sync(0xFFFFFFFF, l_ik_54, 23);
        if (lane >= 23 && lane < 32) {
            s_row_1[23] = __fmaf_rn(-l_ik_54, l_jk_947, s_row_1[23]);
        }
        float l_jk_948 = __shfl_sync(0xFFFFFFFF, l_ik_54, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_54, l_jk_948, s_row_1[24]);
        }
        float l_jk_949 = __shfl_sync(0xFFFFFFFF, l_ik_54, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_54, l_jk_949, s_row_1[25]);
        }
        float l_jk_950 = __shfl_sync(0xFFFFFFFF, l_ik_54, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_54, l_jk_950, s_row_1[26]);
        }
        float l_jk_951 = __shfl_sync(0xFFFFFFFF, l_ik_54, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_54, l_jk_951, s_row_1[27]);
        }
        float l_jk_952 = __shfl_sync(0xFFFFFFFF, l_ik_54, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_54, l_jk_952, s_row_1[28]);
        }
        float l_jk_953 = __shfl_sync(0xFFFFFFFF, l_ik_54, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_54, l_jk_953, s_row_1[29]);
        }
        float l_jk_954 = __shfl_sync(0xFFFFFFFF, l_ik_54, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_54, l_jk_954, s_row_1[30]);
        }
        float l_jk_955 = __shfl_sync(0xFFFFFFFF, l_ik_54, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_54, l_jk_955, s_row_1[31]);
        }
        float piv_55 = __shfl_sync(0xFFFFFFFF, s_row_1[23], 23);
        int valid_k_55 = ((piv_55 > 1e-14f && piv_55 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_287 = rsqrtf(piv_55);
        float inv_d_55 = ((valid_k_55 == 1) ? _rsqrt_287 : 0.0f);
        float l_ik_55 = ((lane >= 23 && lane < 32 && valid_k_55 == 1) ? s_row_1[23] * inv_d_55 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 23] = l_ik_55;
        }
        if (lane == 23) {
            red_smem[23] = inv_d_55;
        }
        float l_jk_956 = __shfl_sync(0xFFFFFFFF, l_ik_55, 24);
        if (lane >= 24 && lane < 32) {
            s_row_1[24] = __fmaf_rn(-l_ik_55, l_jk_956, s_row_1[24]);
        }
        float l_jk_957 = __shfl_sync(0xFFFFFFFF, l_ik_55, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_55, l_jk_957, s_row_1[25]);
        }
        float l_jk_958 = __shfl_sync(0xFFFFFFFF, l_ik_55, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_55, l_jk_958, s_row_1[26]);
        }
        float l_jk_959 = __shfl_sync(0xFFFFFFFF, l_ik_55, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_55, l_jk_959, s_row_1[27]);
        }
        float l_jk_960 = __shfl_sync(0xFFFFFFFF, l_ik_55, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_55, l_jk_960, s_row_1[28]);
        }
        float l_jk_961 = __shfl_sync(0xFFFFFFFF, l_ik_55, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_55, l_jk_961, s_row_1[29]);
        }
        float l_jk_962 = __shfl_sync(0xFFFFFFFF, l_ik_55, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_55, l_jk_962, s_row_1[30]);
        }
        float l_jk_963 = __shfl_sync(0xFFFFFFFF, l_ik_55, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_55, l_jk_963, s_row_1[31]);
        }
        float piv_56 = __shfl_sync(0xFFFFFFFF, s_row_1[24], 24);
        int valid_k_56 = ((piv_56 > 1e-14f && piv_56 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_288 = rsqrtf(piv_56);
        float inv_d_56 = ((valid_k_56 == 1) ? _rsqrt_288 : 0.0f);
        float l_ik_56 = ((lane >= 24 && lane < 32 && valid_k_56 == 1) ? s_row_1[24] * inv_d_56 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 24] = l_ik_56;
        }
        if (lane == 24) {
            red_smem[24] = inv_d_56;
        }
        float l_jk_964 = __shfl_sync(0xFFFFFFFF, l_ik_56, 25);
        if (lane >= 25 && lane < 32) {
            s_row_1[25] = __fmaf_rn(-l_ik_56, l_jk_964, s_row_1[25]);
        }
        float l_jk_965 = __shfl_sync(0xFFFFFFFF, l_ik_56, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_56, l_jk_965, s_row_1[26]);
        }
        float l_jk_966 = __shfl_sync(0xFFFFFFFF, l_ik_56, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_56, l_jk_966, s_row_1[27]);
        }
        float l_jk_967 = __shfl_sync(0xFFFFFFFF, l_ik_56, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_56, l_jk_967, s_row_1[28]);
        }
        float l_jk_968 = __shfl_sync(0xFFFFFFFF, l_ik_56, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_56, l_jk_968, s_row_1[29]);
        }
        float l_jk_969 = __shfl_sync(0xFFFFFFFF, l_ik_56, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_56, l_jk_969, s_row_1[30]);
        }
        float l_jk_970 = __shfl_sync(0xFFFFFFFF, l_ik_56, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_56, l_jk_970, s_row_1[31]);
        }
        float piv_57 = __shfl_sync(0xFFFFFFFF, s_row_1[25], 25);
        int valid_k_57 = ((piv_57 > 1e-14f && piv_57 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_289 = rsqrtf(piv_57);
        float inv_d_57 = ((valid_k_57 == 1) ? _rsqrt_289 : 0.0f);
        float l_ik_57 = ((lane >= 25 && lane < 32 && valid_k_57 == 1) ? s_row_1[25] * inv_d_57 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 25] = l_ik_57;
        }
        if (lane == 25) {
            red_smem[25] = inv_d_57;
        }
        float l_jk_971 = __shfl_sync(0xFFFFFFFF, l_ik_57, 26);
        if (lane >= 26 && lane < 32) {
            s_row_1[26] = __fmaf_rn(-l_ik_57, l_jk_971, s_row_1[26]);
        }
        float l_jk_972 = __shfl_sync(0xFFFFFFFF, l_ik_57, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_57, l_jk_972, s_row_1[27]);
        }
        float l_jk_973 = __shfl_sync(0xFFFFFFFF, l_ik_57, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_57, l_jk_973, s_row_1[28]);
        }
        float l_jk_974 = __shfl_sync(0xFFFFFFFF, l_ik_57, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_57, l_jk_974, s_row_1[29]);
        }
        float l_jk_975 = __shfl_sync(0xFFFFFFFF, l_ik_57, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_57, l_jk_975, s_row_1[30]);
        }
        float l_jk_976 = __shfl_sync(0xFFFFFFFF, l_ik_57, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_57, l_jk_976, s_row_1[31]);
        }
        float piv_58 = __shfl_sync(0xFFFFFFFF, s_row_1[26], 26);
        int valid_k_58 = ((piv_58 > 1e-14f && piv_58 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_290 = rsqrtf(piv_58);
        float inv_d_58 = ((valid_k_58 == 1) ? _rsqrt_290 : 0.0f);
        float l_ik_58 = ((lane >= 26 && lane < 32 && valid_k_58 == 1) ? s_row_1[26] * inv_d_58 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 26] = l_ik_58;
        }
        if (lane == 26) {
            red_smem[26] = inv_d_58;
        }
        float l_jk_977 = __shfl_sync(0xFFFFFFFF, l_ik_58, 27);
        if (lane >= 27 && lane < 32) {
            s_row_1[27] = __fmaf_rn(-l_ik_58, l_jk_977, s_row_1[27]);
        }
        float l_jk_978 = __shfl_sync(0xFFFFFFFF, l_ik_58, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_58, l_jk_978, s_row_1[28]);
        }
        float l_jk_979 = __shfl_sync(0xFFFFFFFF, l_ik_58, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_58, l_jk_979, s_row_1[29]);
        }
        float l_jk_980 = __shfl_sync(0xFFFFFFFF, l_ik_58, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_58, l_jk_980, s_row_1[30]);
        }
        float l_jk_981 = __shfl_sync(0xFFFFFFFF, l_ik_58, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_58, l_jk_981, s_row_1[31]);
        }
        float piv_59 = __shfl_sync(0xFFFFFFFF, s_row_1[27], 27);
        int valid_k_59 = ((piv_59 > 1e-14f && piv_59 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_291 = rsqrtf(piv_59);
        float inv_d_59 = ((valid_k_59 == 1) ? _rsqrt_291 : 0.0f);
        float l_ik_59 = ((lane >= 27 && lane < 32 && valid_k_59 == 1) ? s_row_1[27] * inv_d_59 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 27] = l_ik_59;
        }
        if (lane == 27) {
            red_smem[27] = inv_d_59;
        }
        float l_jk_982 = __shfl_sync(0xFFFFFFFF, l_ik_59, 28);
        if (lane >= 28 && lane < 32) {
            s_row_1[28] = __fmaf_rn(-l_ik_59, l_jk_982, s_row_1[28]);
        }
        float l_jk_983 = __shfl_sync(0xFFFFFFFF, l_ik_59, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_59, l_jk_983, s_row_1[29]);
        }
        float l_jk_984 = __shfl_sync(0xFFFFFFFF, l_ik_59, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_59, l_jk_984, s_row_1[30]);
        }
        float l_jk_985 = __shfl_sync(0xFFFFFFFF, l_ik_59, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_59, l_jk_985, s_row_1[31]);
        }
        float piv_60 = __shfl_sync(0xFFFFFFFF, s_row_1[28], 28);
        int valid_k_60 = ((piv_60 > 1e-14f && piv_60 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_292 = rsqrtf(piv_60);
        float inv_d_60 = ((valid_k_60 == 1) ? _rsqrt_292 : 0.0f);
        float l_ik_60 = ((lane >= 28 && lane < 32 && valid_k_60 == 1) ? s_row_1[28] * inv_d_60 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 28] = l_ik_60;
        }
        if (lane == 28) {
            red_smem[28] = inv_d_60;
        }
        float l_jk_986 = __shfl_sync(0xFFFFFFFF, l_ik_60, 29);
        if (lane >= 29 && lane < 32) {
            s_row_1[29] = __fmaf_rn(-l_ik_60, l_jk_986, s_row_1[29]);
        }
        float l_jk_987 = __shfl_sync(0xFFFFFFFF, l_ik_60, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_60, l_jk_987, s_row_1[30]);
        }
        float l_jk_988 = __shfl_sync(0xFFFFFFFF, l_ik_60, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_60, l_jk_988, s_row_1[31]);
        }
        float piv_61 = __shfl_sync(0xFFFFFFFF, s_row_1[29], 29);
        int valid_k_61 = ((piv_61 > 1e-14f && piv_61 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_293 = rsqrtf(piv_61);
        float inv_d_61 = ((valid_k_61 == 1) ? _rsqrt_293 : 0.0f);
        float l_ik_61 = ((lane >= 29 && lane < 32 && valid_k_61 == 1) ? s_row_1[29] * inv_d_61 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 29] = l_ik_61;
        }
        if (lane == 29) {
            red_smem[29] = inv_d_61;
        }
        float l_jk_989 = __shfl_sync(0xFFFFFFFF, l_ik_61, 30);
        if (lane >= 30 && lane < 32) {
            s_row_1[30] = __fmaf_rn(-l_ik_61, l_jk_989, s_row_1[30]);
        }
        float l_jk_990 = __shfl_sync(0xFFFFFFFF, l_ik_61, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_61, l_jk_990, s_row_1[31]);
        }
        float piv_62 = __shfl_sync(0xFFFFFFFF, s_row_1[30], 30);
        int valid_k_62 = ((piv_62 > 1e-14f && piv_62 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_294 = rsqrtf(piv_62);
        float inv_d_62 = ((valid_k_62 == 1) ? _rsqrt_294 : 0.0f);
        float l_ik_62 = ((lane >= 30 && lane < 32 && valid_k_62 == 1) ? s_row_1[30] * inv_d_62 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 30] = l_ik_62;
        }
        if (lane == 30) {
            red_smem[30] = inv_d_62;
        }
        float l_jk_991 = __shfl_sync(0xFFFFFFFF, l_ik_62, 31);
        if (lane >= 31 && lane < 32) {
            s_row_1[31] = __fmaf_rn(-l_ik_62, l_jk_991, s_row_1[31]);
        }
        float piv_63 = __shfl_sync(0xFFFFFFFF, s_row_1[31], 31);
        int valid_k_63 = ((piv_63 > 1e-14f && piv_63 > s_diag0_1 * 1e-10f) ? 1 : 0);
        float _rsqrt_295 = rsqrtf(piv_63);
        float inv_d_63 = ((valid_k_63 == 1) ? _rsqrt_295 : 0.0f);
        float l_ik_63 = ((lane >= 31 && lane < 32 && valid_k_63 == 1) ? s_row_1[31] * inv_d_63 : 0.0f);
        if (lane < 32) {
            s_smem[lane * 33 + 31] = l_ik_63;
        }
        if (lane == 31) {
            red_smem[31] = inv_d_63;
        }
    }
    __syncthreads();
    if (tid < 128) {
        alignas(8) float b_row_1[32];
        int y_row_off_1 = tid * 33;
        float val_32 = y_smem[y_row_off_1];
        int l_off_32 = 0;
        float bj_32 = val_32 * red_smem[0];
        b_row_1[0] = bj_32;
        b_smem[y_row_off_1] = bj_32;
        float val_33 = y_smem[y_row_off_1 + 1];
        int l_off_33 = 33;
        val_33 = __fmaf_rn(-s_smem[l_off_33], b_row_1[0], val_33);
        float bj_33 = val_33 * red_smem[1];
        b_row_1[1] = bj_33;
        b_smem[y_row_off_1 + 1] = bj_33;
        float val_34 = y_smem[y_row_off_1 + 2];
        int l_off_34 = 66;
        val_34 = __fmaf_rn(-s_smem[l_off_34], b_row_1[0], val_34);
        val_34 = __fmaf_rn(-s_smem[l_off_34 + 1], b_row_1[1], val_34);
        float bj_34 = val_34 * red_smem[2];
        b_row_1[2] = bj_34;
        b_smem[y_row_off_1 + 2] = bj_34;
        float val_35 = y_smem[y_row_off_1 + 3];
        int l_off_35 = 99;
        val_35 = __fmaf_rn(-s_smem[l_off_35], b_row_1[0], val_35);
        val_35 = __fmaf_rn(-s_smem[l_off_35 + 1], b_row_1[1], val_35);
        val_35 = __fmaf_rn(-s_smem[l_off_35 + 2], b_row_1[2], val_35);
        float bj_35 = val_35 * red_smem[3];
        b_row_1[3] = bj_35;
        b_smem[y_row_off_1 + 3] = bj_35;
        float val_36 = y_smem[y_row_off_1 + 4];
        int l_off_36 = 132;
        val_36 = __fmaf_rn(-s_smem[l_off_36], b_row_1[0], val_36);
        val_36 = __fmaf_rn(-s_smem[l_off_36 + 1], b_row_1[1], val_36);
        val_36 = __fmaf_rn(-s_smem[l_off_36 + 2], b_row_1[2], val_36);
        val_36 = __fmaf_rn(-s_smem[l_off_36 + 3], b_row_1[3], val_36);
        float bj_36 = val_36 * red_smem[4];
        b_row_1[4] = bj_36;
        b_smem[y_row_off_1 + 4] = bj_36;
        float val_37 = y_smem[y_row_off_1 + 5];
        int l_off_37 = 165;
        val_37 = __fmaf_rn(-s_smem[l_off_37], b_row_1[0], val_37);
        val_37 = __fmaf_rn(-s_smem[l_off_37 + 1], b_row_1[1], val_37);
        val_37 = __fmaf_rn(-s_smem[l_off_37 + 2], b_row_1[2], val_37);
        val_37 = __fmaf_rn(-s_smem[l_off_37 + 3], b_row_1[3], val_37);
        val_37 = __fmaf_rn(-s_smem[l_off_37 + 4], b_row_1[4], val_37);
        float bj_37 = val_37 * red_smem[5];
        b_row_1[5] = bj_37;
        b_smem[y_row_off_1 + 5] = bj_37;
        float val_38 = y_smem[y_row_off_1 + 6];
        int l_off_38 = 198;
        val_38 = __fmaf_rn(-s_smem[l_off_38], b_row_1[0], val_38);
        val_38 = __fmaf_rn(-s_smem[l_off_38 + 1], b_row_1[1], val_38);
        val_38 = __fmaf_rn(-s_smem[l_off_38 + 2], b_row_1[2], val_38);
        val_38 = __fmaf_rn(-s_smem[l_off_38 + 3], b_row_1[3], val_38);
        val_38 = __fmaf_rn(-s_smem[l_off_38 + 4], b_row_1[4], val_38);
        val_38 = __fmaf_rn(-s_smem[l_off_38 + 5], b_row_1[5], val_38);
        float bj_38 = val_38 * red_smem[6];
        b_row_1[6] = bj_38;
        b_smem[y_row_off_1 + 6] = bj_38;
        float val_39 = y_smem[y_row_off_1 + 7];
        int l_off_39 = 231;
        val_39 = __fmaf_rn(-s_smem[l_off_39], b_row_1[0], val_39);
        val_39 = __fmaf_rn(-s_smem[l_off_39 + 1], b_row_1[1], val_39);
        val_39 = __fmaf_rn(-s_smem[l_off_39 + 2], b_row_1[2], val_39);
        val_39 = __fmaf_rn(-s_smem[l_off_39 + 3], b_row_1[3], val_39);
        val_39 = __fmaf_rn(-s_smem[l_off_39 + 4], b_row_1[4], val_39);
        val_39 = __fmaf_rn(-s_smem[l_off_39 + 5], b_row_1[5], val_39);
        val_39 = __fmaf_rn(-s_smem[l_off_39 + 6], b_row_1[6], val_39);
        float bj_39 = val_39 * red_smem[7];
        b_row_1[7] = bj_39;
        b_smem[y_row_off_1 + 7] = bj_39;
        float val_40 = y_smem[y_row_off_1 + 8];
        int l_off_40 = 264;
        val_40 = __fmaf_rn(-s_smem[l_off_40], b_row_1[0], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 1], b_row_1[1], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 2], b_row_1[2], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 3], b_row_1[3], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 4], b_row_1[4], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 5], b_row_1[5], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 6], b_row_1[6], val_40);
        val_40 = __fmaf_rn(-s_smem[l_off_40 + 7], b_row_1[7], val_40);
        float bj_40 = val_40 * red_smem[8];
        b_row_1[8] = bj_40;
        b_smem[y_row_off_1 + 8] = bj_40;
        float val_41 = y_smem[y_row_off_1 + 9];
        int l_off_41 = 297;
        val_41 = __fmaf_rn(-s_smem[l_off_41], b_row_1[0], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 1], b_row_1[1], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 2], b_row_1[2], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 3], b_row_1[3], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 4], b_row_1[4], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 5], b_row_1[5], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 6], b_row_1[6], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 7], b_row_1[7], val_41);
        val_41 = __fmaf_rn(-s_smem[l_off_41 + 8], b_row_1[8], val_41);
        float bj_41 = val_41 * red_smem[9];
        b_row_1[9] = bj_41;
        b_smem[y_row_off_1 + 9] = bj_41;
        float val_42 = y_smem[y_row_off_1 + 10];
        int l_off_42 = 330;
        val_42 = __fmaf_rn(-s_smem[l_off_42], b_row_1[0], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 1], b_row_1[1], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 2], b_row_1[2], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 3], b_row_1[3], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 4], b_row_1[4], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 5], b_row_1[5], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 6], b_row_1[6], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 7], b_row_1[7], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 8], b_row_1[8], val_42);
        val_42 = __fmaf_rn(-s_smem[l_off_42 + 9], b_row_1[9], val_42);
        float bj_42 = val_42 * red_smem[10];
        b_row_1[10] = bj_42;
        b_smem[y_row_off_1 + 10] = bj_42;
        float val_43 = y_smem[y_row_off_1 + 11];
        int l_off_43 = 363;
        val_43 = __fmaf_rn(-s_smem[l_off_43], b_row_1[0], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 1], b_row_1[1], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 2], b_row_1[2], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 3], b_row_1[3], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 4], b_row_1[4], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 5], b_row_1[5], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 6], b_row_1[6], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 7], b_row_1[7], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 8], b_row_1[8], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 9], b_row_1[9], val_43);
        val_43 = __fmaf_rn(-s_smem[l_off_43 + 10], b_row_1[10], val_43);
        float bj_43 = val_43 * red_smem[11];
        b_row_1[11] = bj_43;
        b_smem[y_row_off_1 + 11] = bj_43;
        float val_44 = y_smem[y_row_off_1 + 12];
        int l_off_44 = 396;
        val_44 = __fmaf_rn(-s_smem[l_off_44], b_row_1[0], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 1], b_row_1[1], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 2], b_row_1[2], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 3], b_row_1[3], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 4], b_row_1[4], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 5], b_row_1[5], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 6], b_row_1[6], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 7], b_row_1[7], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 8], b_row_1[8], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 9], b_row_1[9], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 10], b_row_1[10], val_44);
        val_44 = __fmaf_rn(-s_smem[l_off_44 + 11], b_row_1[11], val_44);
        float bj_44 = val_44 * red_smem[12];
        b_row_1[12] = bj_44;
        b_smem[y_row_off_1 + 12] = bj_44;
        float val_45 = y_smem[y_row_off_1 + 13];
        int l_off_45 = 429;
        val_45 = __fmaf_rn(-s_smem[l_off_45], b_row_1[0], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 1], b_row_1[1], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 2], b_row_1[2], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 3], b_row_1[3], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 4], b_row_1[4], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 5], b_row_1[5], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 6], b_row_1[6], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 7], b_row_1[7], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 8], b_row_1[8], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 9], b_row_1[9], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 10], b_row_1[10], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 11], b_row_1[11], val_45);
        val_45 = __fmaf_rn(-s_smem[l_off_45 + 12], b_row_1[12], val_45);
        float bj_45 = val_45 * red_smem[13];
        b_row_1[13] = bj_45;
        b_smem[y_row_off_1 + 13] = bj_45;
        float val_46 = y_smem[y_row_off_1 + 14];
        int l_off_46 = 462;
        val_46 = __fmaf_rn(-s_smem[l_off_46], b_row_1[0], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 1], b_row_1[1], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 2], b_row_1[2], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 3], b_row_1[3], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 4], b_row_1[4], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 5], b_row_1[5], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 6], b_row_1[6], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 7], b_row_1[7], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 8], b_row_1[8], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 9], b_row_1[9], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 10], b_row_1[10], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 11], b_row_1[11], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 12], b_row_1[12], val_46);
        val_46 = __fmaf_rn(-s_smem[l_off_46 + 13], b_row_1[13], val_46);
        float bj_46 = val_46 * red_smem[14];
        b_row_1[14] = bj_46;
        b_smem[y_row_off_1 + 14] = bj_46;
        float val_47 = y_smem[y_row_off_1 + 15];
        int l_off_47 = 495;
        val_47 = __fmaf_rn(-s_smem[l_off_47], b_row_1[0], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 1], b_row_1[1], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 2], b_row_1[2], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 3], b_row_1[3], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 4], b_row_1[4], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 5], b_row_1[5], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 6], b_row_1[6], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 7], b_row_1[7], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 8], b_row_1[8], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 9], b_row_1[9], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 10], b_row_1[10], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 11], b_row_1[11], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 12], b_row_1[12], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 13], b_row_1[13], val_47);
        val_47 = __fmaf_rn(-s_smem[l_off_47 + 14], b_row_1[14], val_47);
        float bj_47 = val_47 * red_smem[15];
        b_row_1[15] = bj_47;
        b_smem[y_row_off_1 + 15] = bj_47;
        float val_48 = y_smem[y_row_off_1 + 16];
        int l_off_48 = 528;
        val_48 = __fmaf_rn(-s_smem[l_off_48], b_row_1[0], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 1], b_row_1[1], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 2], b_row_1[2], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 3], b_row_1[3], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 4], b_row_1[4], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 5], b_row_1[5], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 6], b_row_1[6], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 7], b_row_1[7], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 8], b_row_1[8], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 9], b_row_1[9], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 10], b_row_1[10], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 11], b_row_1[11], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 12], b_row_1[12], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 13], b_row_1[13], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 14], b_row_1[14], val_48);
        val_48 = __fmaf_rn(-s_smem[l_off_48 + 15], b_row_1[15], val_48);
        float bj_48 = val_48 * red_smem[16];
        b_row_1[16] = bj_48;
        b_smem[y_row_off_1 + 16] = bj_48;
        float val_49 = y_smem[y_row_off_1 + 17];
        int l_off_49 = 561;
        val_49 = __fmaf_rn(-s_smem[l_off_49], b_row_1[0], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 1], b_row_1[1], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 2], b_row_1[2], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 3], b_row_1[3], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 4], b_row_1[4], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 5], b_row_1[5], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 6], b_row_1[6], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 7], b_row_1[7], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 8], b_row_1[8], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 9], b_row_1[9], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 10], b_row_1[10], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 11], b_row_1[11], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 12], b_row_1[12], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 13], b_row_1[13], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 14], b_row_1[14], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 15], b_row_1[15], val_49);
        val_49 = __fmaf_rn(-s_smem[l_off_49 + 16], b_row_1[16], val_49);
        float bj_49 = val_49 * red_smem[17];
        b_row_1[17] = bj_49;
        b_smem[y_row_off_1 + 17] = bj_49;
        float val_50 = y_smem[y_row_off_1 + 18];
        int l_off_50 = 594;
        val_50 = __fmaf_rn(-s_smem[l_off_50], b_row_1[0], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 1], b_row_1[1], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 2], b_row_1[2], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 3], b_row_1[3], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 4], b_row_1[4], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 5], b_row_1[5], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 6], b_row_1[6], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 7], b_row_1[7], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 8], b_row_1[8], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 9], b_row_1[9], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 10], b_row_1[10], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 11], b_row_1[11], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 12], b_row_1[12], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 13], b_row_1[13], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 14], b_row_1[14], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 15], b_row_1[15], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 16], b_row_1[16], val_50);
        val_50 = __fmaf_rn(-s_smem[l_off_50 + 17], b_row_1[17], val_50);
        float bj_50 = val_50 * red_smem[18];
        b_row_1[18] = bj_50;
        b_smem[y_row_off_1 + 18] = bj_50;
        float val_51 = y_smem[y_row_off_1 + 19];
        int l_off_51 = 627;
        val_51 = __fmaf_rn(-s_smem[l_off_51], b_row_1[0], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 1], b_row_1[1], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 2], b_row_1[2], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 3], b_row_1[3], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 4], b_row_1[4], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 5], b_row_1[5], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 6], b_row_1[6], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 7], b_row_1[7], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 8], b_row_1[8], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 9], b_row_1[9], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 10], b_row_1[10], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 11], b_row_1[11], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 12], b_row_1[12], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 13], b_row_1[13], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 14], b_row_1[14], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 15], b_row_1[15], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 16], b_row_1[16], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 17], b_row_1[17], val_51);
        val_51 = __fmaf_rn(-s_smem[l_off_51 + 18], b_row_1[18], val_51);
        float bj_51 = val_51 * red_smem[19];
        b_row_1[19] = bj_51;
        b_smem[y_row_off_1 + 19] = bj_51;
        float val_52 = y_smem[y_row_off_1 + 20];
        int l_off_52 = 660;
        val_52 = __fmaf_rn(-s_smem[l_off_52], b_row_1[0], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 1], b_row_1[1], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 2], b_row_1[2], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 3], b_row_1[3], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 4], b_row_1[4], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 5], b_row_1[5], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 6], b_row_1[6], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 7], b_row_1[7], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 8], b_row_1[8], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 9], b_row_1[9], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 10], b_row_1[10], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 11], b_row_1[11], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 12], b_row_1[12], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 13], b_row_1[13], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 14], b_row_1[14], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 15], b_row_1[15], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 16], b_row_1[16], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 17], b_row_1[17], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 18], b_row_1[18], val_52);
        val_52 = __fmaf_rn(-s_smem[l_off_52 + 19], b_row_1[19], val_52);
        float bj_52 = val_52 * red_smem[20];
        b_row_1[20] = bj_52;
        b_smem[y_row_off_1 + 20] = bj_52;
        float val_53 = y_smem[y_row_off_1 + 21];
        int l_off_53 = 693;
        val_53 = __fmaf_rn(-s_smem[l_off_53], b_row_1[0], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 1], b_row_1[1], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 2], b_row_1[2], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 3], b_row_1[3], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 4], b_row_1[4], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 5], b_row_1[5], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 6], b_row_1[6], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 7], b_row_1[7], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 8], b_row_1[8], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 9], b_row_1[9], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 10], b_row_1[10], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 11], b_row_1[11], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 12], b_row_1[12], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 13], b_row_1[13], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 14], b_row_1[14], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 15], b_row_1[15], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 16], b_row_1[16], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 17], b_row_1[17], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 18], b_row_1[18], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 19], b_row_1[19], val_53);
        val_53 = __fmaf_rn(-s_smem[l_off_53 + 20], b_row_1[20], val_53);
        float bj_53 = val_53 * red_smem[21];
        b_row_1[21] = bj_53;
        b_smem[y_row_off_1 + 21] = bj_53;
        float val_54 = y_smem[y_row_off_1 + 22];
        int l_off_54 = 726;
        val_54 = __fmaf_rn(-s_smem[l_off_54], b_row_1[0], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 1], b_row_1[1], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 2], b_row_1[2], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 3], b_row_1[3], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 4], b_row_1[4], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 5], b_row_1[5], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 6], b_row_1[6], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 7], b_row_1[7], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 8], b_row_1[8], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 9], b_row_1[9], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 10], b_row_1[10], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 11], b_row_1[11], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 12], b_row_1[12], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 13], b_row_1[13], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 14], b_row_1[14], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 15], b_row_1[15], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 16], b_row_1[16], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 17], b_row_1[17], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 18], b_row_1[18], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 19], b_row_1[19], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 20], b_row_1[20], val_54);
        val_54 = __fmaf_rn(-s_smem[l_off_54 + 21], b_row_1[21], val_54);
        float bj_54 = val_54 * red_smem[22];
        b_row_1[22] = bj_54;
        b_smem[y_row_off_1 + 22] = bj_54;
        float val_55 = y_smem[y_row_off_1 + 23];
        int l_off_55 = 759;
        val_55 = __fmaf_rn(-s_smem[l_off_55], b_row_1[0], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 1], b_row_1[1], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 2], b_row_1[2], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 3], b_row_1[3], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 4], b_row_1[4], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 5], b_row_1[5], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 6], b_row_1[6], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 7], b_row_1[7], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 8], b_row_1[8], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 9], b_row_1[9], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 10], b_row_1[10], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 11], b_row_1[11], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 12], b_row_1[12], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 13], b_row_1[13], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 14], b_row_1[14], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 15], b_row_1[15], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 16], b_row_1[16], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 17], b_row_1[17], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 18], b_row_1[18], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 19], b_row_1[19], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 20], b_row_1[20], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 21], b_row_1[21], val_55);
        val_55 = __fmaf_rn(-s_smem[l_off_55 + 22], b_row_1[22], val_55);
        float bj_55 = val_55 * red_smem[23];
        b_row_1[23] = bj_55;
        b_smem[y_row_off_1 + 23] = bj_55;
        float val_56 = y_smem[y_row_off_1 + 24];
        int l_off_56 = 792;
        val_56 = __fmaf_rn(-s_smem[l_off_56], b_row_1[0], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 1], b_row_1[1], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 2], b_row_1[2], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 3], b_row_1[3], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 4], b_row_1[4], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 5], b_row_1[5], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 6], b_row_1[6], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 7], b_row_1[7], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 8], b_row_1[8], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 9], b_row_1[9], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 10], b_row_1[10], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 11], b_row_1[11], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 12], b_row_1[12], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 13], b_row_1[13], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 14], b_row_1[14], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 15], b_row_1[15], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 16], b_row_1[16], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 17], b_row_1[17], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 18], b_row_1[18], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 19], b_row_1[19], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 20], b_row_1[20], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 21], b_row_1[21], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 22], b_row_1[22], val_56);
        val_56 = __fmaf_rn(-s_smem[l_off_56 + 23], b_row_1[23], val_56);
        float bj_56 = val_56 * red_smem[24];
        b_row_1[24] = bj_56;
        b_smem[y_row_off_1 + 24] = bj_56;
        float val_57 = y_smem[y_row_off_1 + 25];
        int l_off_57 = 825;
        val_57 = __fmaf_rn(-s_smem[l_off_57], b_row_1[0], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 1], b_row_1[1], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 2], b_row_1[2], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 3], b_row_1[3], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 4], b_row_1[4], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 5], b_row_1[5], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 6], b_row_1[6], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 7], b_row_1[7], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 8], b_row_1[8], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 9], b_row_1[9], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 10], b_row_1[10], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 11], b_row_1[11], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 12], b_row_1[12], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 13], b_row_1[13], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 14], b_row_1[14], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 15], b_row_1[15], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 16], b_row_1[16], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 17], b_row_1[17], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 18], b_row_1[18], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 19], b_row_1[19], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 20], b_row_1[20], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 21], b_row_1[21], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 22], b_row_1[22], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 23], b_row_1[23], val_57);
        val_57 = __fmaf_rn(-s_smem[l_off_57 + 24], b_row_1[24], val_57);
        float bj_57 = val_57 * red_smem[25];
        b_row_1[25] = bj_57;
        b_smem[y_row_off_1 + 25] = bj_57;
        float val_58 = y_smem[y_row_off_1 + 26];
        int l_off_58 = 858;
        val_58 = __fmaf_rn(-s_smem[l_off_58], b_row_1[0], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 1], b_row_1[1], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 2], b_row_1[2], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 3], b_row_1[3], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 4], b_row_1[4], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 5], b_row_1[5], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 6], b_row_1[6], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 7], b_row_1[7], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 8], b_row_1[8], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 9], b_row_1[9], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 10], b_row_1[10], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 11], b_row_1[11], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 12], b_row_1[12], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 13], b_row_1[13], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 14], b_row_1[14], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 15], b_row_1[15], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 16], b_row_1[16], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 17], b_row_1[17], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 18], b_row_1[18], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 19], b_row_1[19], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 20], b_row_1[20], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 21], b_row_1[21], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 22], b_row_1[22], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 23], b_row_1[23], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 24], b_row_1[24], val_58);
        val_58 = __fmaf_rn(-s_smem[l_off_58 + 25], b_row_1[25], val_58);
        float bj_58 = val_58 * red_smem[26];
        b_row_1[26] = bj_58;
        b_smem[y_row_off_1 + 26] = bj_58;
        float val_59 = y_smem[y_row_off_1 + 27];
        int l_off_59 = 891;
        val_59 = __fmaf_rn(-s_smem[l_off_59], b_row_1[0], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 1], b_row_1[1], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 2], b_row_1[2], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 3], b_row_1[3], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 4], b_row_1[4], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 5], b_row_1[5], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 6], b_row_1[6], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 7], b_row_1[7], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 8], b_row_1[8], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 9], b_row_1[9], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 10], b_row_1[10], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 11], b_row_1[11], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 12], b_row_1[12], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 13], b_row_1[13], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 14], b_row_1[14], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 15], b_row_1[15], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 16], b_row_1[16], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 17], b_row_1[17], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 18], b_row_1[18], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 19], b_row_1[19], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 20], b_row_1[20], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 21], b_row_1[21], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 22], b_row_1[22], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 23], b_row_1[23], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 24], b_row_1[24], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 25], b_row_1[25], val_59);
        val_59 = __fmaf_rn(-s_smem[l_off_59 + 26], b_row_1[26], val_59);
        float bj_59 = val_59 * red_smem[27];
        b_row_1[27] = bj_59;
        b_smem[y_row_off_1 + 27] = bj_59;
        float val_60 = y_smem[y_row_off_1 + 28];
        int l_off_60 = 924;
        val_60 = __fmaf_rn(-s_smem[l_off_60], b_row_1[0], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 1], b_row_1[1], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 2], b_row_1[2], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 3], b_row_1[3], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 4], b_row_1[4], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 5], b_row_1[5], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 6], b_row_1[6], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 7], b_row_1[7], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 8], b_row_1[8], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 9], b_row_1[9], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 10], b_row_1[10], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 11], b_row_1[11], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 12], b_row_1[12], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 13], b_row_1[13], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 14], b_row_1[14], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 15], b_row_1[15], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 16], b_row_1[16], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 17], b_row_1[17], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 18], b_row_1[18], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 19], b_row_1[19], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 20], b_row_1[20], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 21], b_row_1[21], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 22], b_row_1[22], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 23], b_row_1[23], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 24], b_row_1[24], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 25], b_row_1[25], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 26], b_row_1[26], val_60);
        val_60 = __fmaf_rn(-s_smem[l_off_60 + 27], b_row_1[27], val_60);
        float bj_60 = val_60 * red_smem[28];
        b_row_1[28] = bj_60;
        b_smem[y_row_off_1 + 28] = bj_60;
        float val_61 = y_smem[y_row_off_1 + 29];
        int l_off_61 = 957;
        val_61 = __fmaf_rn(-s_smem[l_off_61], b_row_1[0], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 1], b_row_1[1], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 2], b_row_1[2], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 3], b_row_1[3], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 4], b_row_1[4], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 5], b_row_1[5], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 6], b_row_1[6], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 7], b_row_1[7], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 8], b_row_1[8], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 9], b_row_1[9], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 10], b_row_1[10], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 11], b_row_1[11], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 12], b_row_1[12], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 13], b_row_1[13], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 14], b_row_1[14], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 15], b_row_1[15], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 16], b_row_1[16], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 17], b_row_1[17], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 18], b_row_1[18], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 19], b_row_1[19], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 20], b_row_1[20], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 21], b_row_1[21], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 22], b_row_1[22], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 23], b_row_1[23], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 24], b_row_1[24], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 25], b_row_1[25], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 26], b_row_1[26], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 27], b_row_1[27], val_61);
        val_61 = __fmaf_rn(-s_smem[l_off_61 + 28], b_row_1[28], val_61);
        float bj_61 = val_61 * red_smem[29];
        b_row_1[29] = bj_61;
        b_smem[y_row_off_1 + 29] = bj_61;
        float val_62 = y_smem[y_row_off_1 + 30];
        int l_off_62 = 990;
        val_62 = __fmaf_rn(-s_smem[l_off_62], b_row_1[0], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 1], b_row_1[1], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 2], b_row_1[2], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 3], b_row_1[3], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 4], b_row_1[4], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 5], b_row_1[5], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 6], b_row_1[6], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 7], b_row_1[7], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 8], b_row_1[8], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 9], b_row_1[9], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 10], b_row_1[10], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 11], b_row_1[11], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 12], b_row_1[12], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 13], b_row_1[13], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 14], b_row_1[14], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 15], b_row_1[15], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 16], b_row_1[16], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 17], b_row_1[17], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 18], b_row_1[18], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 19], b_row_1[19], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 20], b_row_1[20], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 21], b_row_1[21], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 22], b_row_1[22], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 23], b_row_1[23], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 24], b_row_1[24], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 25], b_row_1[25], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 26], b_row_1[26], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 27], b_row_1[27], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 28], b_row_1[28], val_62);
        val_62 = __fmaf_rn(-s_smem[l_off_62 + 29], b_row_1[29], val_62);
        float bj_62 = val_62 * red_smem[30];
        b_row_1[30] = bj_62;
        b_smem[y_row_off_1 + 30] = bj_62;
        float val_63 = y_smem[y_row_off_1 + 31];
        int l_off_63 = 1023;
        val_63 = __fmaf_rn(-s_smem[l_off_63], b_row_1[0], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 1], b_row_1[1], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 2], b_row_1[2], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 3], b_row_1[3], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 4], b_row_1[4], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 5], b_row_1[5], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 6], b_row_1[6], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 7], b_row_1[7], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 8], b_row_1[8], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 9], b_row_1[9], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 10], b_row_1[10], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 11], b_row_1[11], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 12], b_row_1[12], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 13], b_row_1[13], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 14], b_row_1[14], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 15], b_row_1[15], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 16], b_row_1[16], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 17], b_row_1[17], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 18], b_row_1[18], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 19], b_row_1[19], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 20], b_row_1[20], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 21], b_row_1[21], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 22], b_row_1[22], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 23], b_row_1[23], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 24], b_row_1[24], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 25], b_row_1[25], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 26], b_row_1[26], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 27], b_row_1[27], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 28], b_row_1[28], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 29], b_row_1[29], val_63);
        val_63 = __fmaf_rn(-s_smem[l_off_63 + 30], b_row_1[30], val_63);
        float bj_63 = val_63 * red_smem[31];
        b_row_1[31] = bj_63;
        b_smem[y_row_off_1 + 31] = bj_63;
    }
    __syncthreads();
    int out_head = bh_kv * 128 * 32;
    int lin_b_32 = tid;
    int row_h_32 = lin_b_32 / 32;
    int col_j_32 = lin_b_32 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_32)) + (0)) = b_smem[row_h_32 * 33 + col_j_32];
    int lin_b_33 = tid + 256;
    int row_h_33 = lin_b_33 / 32;
    int col_j_33 = lin_b_33 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_33)) + (0)) = b_smem[row_h_33 * 33 + col_j_33];
    int lin_b_34 = tid + 512;
    int row_h_34 = lin_b_34 / 32;
    int col_j_34 = lin_b_34 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_34)) + (0)) = b_smem[row_h_34 * 33 + col_j_34];
    int lin_b_35 = tid + 768;
    int row_h_35 = lin_b_35 / 32;
    int col_j_35 = lin_b_35 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_35)) + (0)) = b_smem[row_h_35 * 33 + col_j_35];
    int lin_b_36 = tid + 1024;
    int row_h_36 = lin_b_36 / 32;
    int col_j_36 = lin_b_36 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_36)) + (0)) = b_smem[row_h_36 * 33 + col_j_36];
    int lin_b_37 = tid + 1280;
    int row_h_37 = lin_b_37 / 32;
    int col_j_37 = lin_b_37 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_37)) + (0)) = b_smem[row_h_37 * 33 + col_j_37];
    int lin_b_38 = tid + 1536;
    int row_h_38 = lin_b_38 / 32;
    int col_j_38 = lin_b_38 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_38)) + (0)) = b_smem[row_h_38 * 33 + col_j_38];
    int lin_b_39 = tid + 1792;
    int row_h_39 = lin_b_39 / 32;
    int col_j_39 = lin_b_39 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_39)) + (0)) = b_smem[row_h_39 * 33 + col_j_39];
    int lin_b_40 = tid + 2048;
    int row_h_40 = lin_b_40 / 32;
    int col_j_40 = lin_b_40 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_40)) + (0)) = b_smem[row_h_40 * 33 + col_j_40];
    int lin_b_41 = tid + 2304;
    int row_h_41 = lin_b_41 / 32;
    int col_j_41 = lin_b_41 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_41)) + (0)) = b_smem[row_h_41 * 33 + col_j_41];
    int lin_b_42 = tid + 2560;
    int row_h_42 = lin_b_42 / 32;
    int col_j_42 = lin_b_42 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_42)) + (0)) = b_smem[row_h_42 * 33 + col_j_42];
    int lin_b_43 = tid + 2816;
    int row_h_43 = lin_b_43 / 32;
    int col_j_43 = lin_b_43 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_43)) + (0)) = b_smem[row_h_43 * 33 + col_j_43];
    int lin_b_44 = tid + 3072;
    int row_h_44 = lin_b_44 / 32;
    int col_j_44 = lin_b_44 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_44)) + (0)) = b_smem[row_h_44 * 33 + col_j_44];
    int lin_b_45 = tid + 3328;
    int row_h_45 = lin_b_45 / 32;
    int col_j_45 = lin_b_45 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_45)) + (0)) = b_smem[row_h_45 * 33 + col_j_45];
    int lin_b_46 = tid + 3584;
    int row_h_46 = lin_b_46 / 32;
    int col_j_46 = lin_b_46 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_46)) + (0)) = b_smem[row_h_46 * 33 + col_j_46];
    int lin_b_47 = tid + 3840;
    int row_h_47 = lin_b_47 / 32;
    int col_j_47 = lin_b_47 % 32;
    *(reinterpret_cast<float*>(B_rot + (out_head + lin_b_47)) + (0)) = b_smem[row_h_47 * 33 + col_j_47];
}

} // extern "C"
