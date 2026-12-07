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
kernel_cake_deco_fp8_attention_112fd630dfb5c5f64169(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, float* __restrict__ mean_k, float* __restrict__ v_scale_head, float* __restrict__ v_mean_head, float* __restrict__ B_rot, unsigned int* __restrict__ q8, unsigned int* __restrict__ qc8, unsigned int* __restrict__ k8, unsigned int* __restrict__ kc8, unsigned int* __restrict__ v8, float* __restrict__ q_scale, float* __restrict__ k_scale, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h, int v_stride_b, int v_stride_s, int v_stride_h)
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
    float* vm_smem = reinterpret_cast<float*>(smem_raw + 64);
    const int vm_addr = smem + 64;
    float* vs_smem = reinterpret_cast<float*>(smem_raw + 576);
    const int vs_addr = smem + 576;

    // === Task calls (declaration order) ===
    int max_blocks = ((num_q_blocks > num_kv_blocks) ? num_q_blocks : num_kv_blocks);
    int blk = bid % max_blocks;
    int bh_q = bid / max_blocks;
    int batch = bh_q / num_q_heads;
    int h_q = bh_q % num_q_heads;
    int group = num_q_heads / num_kv_heads;
    int h_kv = h_q / group;
    int bh_kv = batch * num_kv_heads + h_kv;
    int is_kv_owner = ((h_q % group == 0) ? 1 : 0);
    int do_q = ((blk < num_q_blocks) ? 1 : 0);
    int do_kv = ((is_kv_owner == 1 && blk < num_kv_blocks) ? 1 : 0);
    int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
    int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
    int kv_start = ((is_varlen != 0) ? cu_seqlens_kv[batch] : 0);
    int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - kv_start : seqlen_kv);
    int sub = tid & 7;
    int trow = tid >> 3;
    int col_e = sub * 8;
    float sgn_hi = (((105 >> sub & 1) == 1) ? -1.0f : 1.0f);
    int s_q_pad = num_q_blocks * 128;
    int s_kv_pad = num_kv_blocks * 128;
    int tok_base = blk * 128;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int b_sub_off = sub * 4;
    int comp_words = 0;
    alignas(8) float tmp[8];
    alignas(8) float row_buf[8];
    if (do_kv == 1) {
        if (tid < 64) {
            float _rcp_0 = __frcp_rn(v_scale_head[bh_kv * 64 + tid]);
            vs_smem[tid] = _rcp_0;
            vm_smem[tid] = v_mean_head[bh_kv * 64 + tid];
        }
        __syncthreads();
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
        int k_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + h_kv * k_stride_h + col_e;
        alignas(8) float kvals[32];
        float kmax = 0.0f;
        for (int ps = 0; ps < 4; ps++) {
            int tok = tok_base + ps * 32 + trow;
            int valid = ((tok < s_kv) ? 1 : 0);
            alignas(8) float kload[8];
            if (valid == 1) {
                {
                    const uint4* _vptr_2 = reinterpret_cast<const uint4*>(K + (k_base + tok * k_stride_s) + 0);
                    uint4 _vld_2[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_2[_blk] = _vptr_2[_blk];
                        uint32_t* _vpairs_2 = reinterpret_cast<uint32_t*>(&_vld_2[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&kload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) << 16);
                            (&kload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_2[_pair]) & 0xffff0000u);
                        }
                    }
                }
                float _sub_3;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_3) : "f"(kload[0]), "f"(mk[0]));
                row_buf[0] = _sub_3;
                float _sub_4;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_4) : "f"(kload[1]), "f"(mk[1]));
                row_buf[1] = _sub_4;
                float _sub_5;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_5) : "f"(kload[2]), "f"(mk[2]));
                row_buf[2] = _sub_5;
                float _sub_6;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_6) : "f"(kload[3]), "f"(mk[3]));
                row_buf[3] = _sub_6;
                float _sub_7;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_7) : "f"(kload[4]), "f"(mk[4]));
                row_buf[4] = _sub_7;
                float _sub_8;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_8) : "f"(kload[5]), "f"(mk[5]));
                row_buf[5] = _sub_8;
                float _sub_9;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_9) : "f"(kload[6]), "f"(mk[6]));
                row_buf[6] = _sub_9;
                float _sub_10;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_10) : "f"(kload[7]), "f"(mk[7]));
                row_buf[7] = _sub_10;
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
            float _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
            tmp[0] = _shfl_xor_sync_11;
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
            tmp[1] = _shfl_xor_sync_12;
            float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
            tmp[2] = _shfl_xor_sync_13;
            float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
            tmp[3] = _shfl_xor_sync_14;
            float _shfl_xor_sync_15 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
            tmp[4] = _shfl_xor_sync_15;
            float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
            tmp[5] = _shfl_xor_sync_16;
            float _shfl_xor_sync_17 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
            tmp[6] = _shfl_xor_sync_17;
            float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
            tmp[7] = _shfl_xor_sync_18;
            row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_19 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
            tmp[0] = _shfl_xor_sync_19;
            float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
            tmp[1] = _shfl_xor_sync_20;
            float _shfl_xor_sync_21 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
            tmp[2] = _shfl_xor_sync_21;
            float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
            tmp[3] = _shfl_xor_sync_22;
            float _shfl_xor_sync_23 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
            tmp[4] = _shfl_xor_sync_23;
            float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
            tmp[5] = _shfl_xor_sync_24;
            float _shfl_xor_sync_25 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
            tmp[6] = _shfl_xor_sync_25;
            float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
            tmp[7] = _shfl_xor_sync_26;
            row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_27 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
            tmp[0] = _shfl_xor_sync_27;
            float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
            tmp[1] = _shfl_xor_sync_28;
            float _shfl_xor_sync_29 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
            tmp[2] = _shfl_xor_sync_29;
            float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
            tmp[3] = _shfl_xor_sync_30;
            float _shfl_xor_sync_31 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
            tmp[4] = _shfl_xor_sync_31;
            float _shfl_xor_sync_32 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
            tmp[5] = _shfl_xor_sync_32;
            float _shfl_xor_sync_33 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
            tmp[6] = _shfl_xor_sync_33;
            float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
            tmp[7] = _shfl_xor_sync_34;
            row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float kv_0 = ((valid == 1) ? row_buf[0] : 0.0f);
            kvals[ps * 8] = kv_0;
            kmax = fmaxf(kmax, fabsf(kv_0));
            float kv_1 = ((valid == 1) ? row_buf[1] : 0.0f);
            kvals[ps * 8 + 1] = kv_1;
            kmax = fmaxf(kmax, fabsf(kv_1));
            float kv_2 = ((valid == 1) ? row_buf[2] : 0.0f);
            kvals[ps * 8 + 2] = kv_2;
            kmax = fmaxf(kmax, fabsf(kv_2));
            float kv_3 = ((valid == 1) ? row_buf[3] : 0.0f);
            kvals[ps * 8 + 3] = kv_3;
            kmax = fmaxf(kmax, fabsf(kv_3));
            float kv_4 = ((valid == 1) ? row_buf[4] : 0.0f);
            kvals[ps * 8 + 4] = kv_4;
            kmax = fmaxf(kmax, fabsf(kv_4));
            float kv_5 = ((valid == 1) ? row_buf[5] : 0.0f);
            kvals[ps * 8 + 5] = kv_5;
            kmax = fmaxf(kmax, fabsf(kv_5));
            float kv_6 = ((valid == 1) ? row_buf[6] : 0.0f);
            kvals[ps * 8 + 6] = kv_6;
            kmax = fmaxf(kmax, fabsf(kv_6));
            float kv_7 = ((valid == 1) ? row_buf[7] : 0.0f);
            kvals[ps * 8 + 7] = kv_7;
            kmax = fmaxf(kmax, fabsf(kv_7));
        }
        for (int stage = 0; stage < 5; stage++) {
            float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, kmax, 16 >> stage);
            kmax = fmaxf(kmax, _shfl_xor_sync_35);
        }
        if (lane == 0) {
            amax_part[warp] = kmax;
        }
        __syncthreads();
        kmax = amax_part[lane & 7];
        for (int stage_1 = 0; stage_1 < 3; stage_1++) {
            float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, kmax, 4 >> stage_1);
            kmax = fmaxf(kmax, _shfl_xor_sync_36);
        }
        kmax = fmaxf(kmax, 1e-12f);
        float ks = __fdiv_rn(kmax, 448.0f);
        float kinv = __fdiv_rn(448.0f, kmax);
        if (tid == 0) {
            *(reinterpret_cast<float*>(k_scale + (bh_kv * num_kv_blocks + blk)) + (0)) = ks;
        }
        float kinv_proj = kinv * 1.0f;
        float kinv_res = kinv * 1.0f;
        for (int ps_1 = 0; ps_1 < 4; ps_1++) {
            int tok2 = tok_base + ps_1 * 32 + trow;
            int valid2 = ((tok2 < s_kv) ? 1 : 0);
            alignas(8) unsigned int kw[2];
            alignas(8) float khat[8];
            alignas(8) unsigned int h16[4];
            uint16_t p_lo_0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo_0) : "f"(kvals[ps_1 * 8 + 1] * kinv), "f"(kvals[ps_1 * 8] * kinv));
            uint16_t p_hi_0;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi_0) : "f"(kvals[ps_1 * 8 + 3] * kinv), "f"(kvals[ps_1 * 8 + 2] * kinv));
            uint32_t _mov_b32_pack_u16x2_37;
            asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_37) : "h"(p_lo_0), "h"(p_hi_0));
            kw[0] = _mov_b32_pack_u16x2_37;
            uint16_t p_lo_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo_1) : "f"(kvals[ps_1 * 8 + 4 + 1] * kinv), "f"(kvals[ps_1 * 8 + 4] * kinv));
            uint16_t p_hi_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi_1) : "f"(kvals[ps_1 * 8 + 4 + 3] * kinv), "f"(kvals[ps_1 * 8 + 4 + 2] * kinv));
            uint32_t _mov_b32_pack_u16x2_38;
            asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_38) : "h"(p_lo_1), "h"(p_hi_1));
            kw[1] = _mov_b32_pack_u16x2_38;
            reinterpret_cast<int2*>(k8 + ((bh_kv * s_kv_pad + tok2) * 64 + col_e >> 2))[0] = reinterpret_cast<int2*>(kw)[0];
        }
        alignas(8) float vm_reg[8];
        alignas(8) float vs_reg[8];
        vm_reg[0] = vm_smem[col_e];
        vs_reg[0] = vs_smem[col_e];
        vm_reg[1] = vm_smem[col_e + 1];
        vs_reg[1] = vs_smem[col_e + 1];
        vm_reg[2] = vm_smem[col_e + 2];
        vs_reg[2] = vs_smem[col_e + 2];
        vm_reg[3] = vm_smem[col_e + 3];
        vs_reg[3] = vs_smem[col_e + 3];
        vm_reg[4] = vm_smem[col_e + 4];
        vs_reg[4] = vs_smem[col_e + 4];
        vm_reg[5] = vm_smem[col_e + 5];
        vs_reg[5] = vs_smem[col_e + 5];
        vm_reg[6] = vm_smem[col_e + 6];
        vs_reg[6] = vs_smem[col_e + 6];
        vm_reg[7] = vm_smem[col_e + 7];
        vs_reg[7] = vs_smem[col_e + 7];
        int v_base = ((is_varlen != 0) ? kv_start * v_stride_s : batch * v_stride_b) + h_kv * v_stride_h + col_e;
        for (int ps_2 = 0; ps_2 < 4; ps_2++) {
            int vtok = tok_base + ps_2 * 32 + trow;
            int vvalid = ((vtok < s_kv) ? 1 : 0);
            alignas(8) float vload[8];
            if (vvalid == 1) {
                {
                    const uint4* _vptr_39 = reinterpret_cast<const uint4*>(V + (v_base + vtok * v_stride_s) + 0);
                    uint4 _vld_39[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_39[_blk] = _vptr_39[_blk];
                        uint32_t* _vpairs_39 = reinterpret_cast<uint32_t*>(&_vld_39[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_39[_pair]) << 16);
                            (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_39[_pair]) & 0xffff0000u);
                        }
                    }
                }
            }
            alignas(8) unsigned int vw[2];
            float v0_0 = ((vvalid == 1) ? (vload[0] - vm_reg[0]) * vs_reg[0] : 0.0f);
            float v1_0 = ((vvalid == 1) ? (vload[1] - vm_reg[1]) * vs_reg[1] : 0.0f);
            float v2_0 = ((vvalid == 1) ? (vload[2] - vm_reg[2]) * vs_reg[2] : 0.0f);
            float v3_0 = ((vvalid == 1) ? (vload[3] - vm_reg[3]) * vs_reg[3] : 0.0f);
            uint16_t _cvt_satfinite_e4m3x2_f32_41;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_41) : "f"(v1_0), "f"(v0_0));
            uint16_t _cvt_satfinite_e4m3x2_f32_42;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_42) : "f"(v3_0), "f"(v2_0));
            uint32_t _mov_b32_pack_u16x2_40;
            asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_40) : "h"(_cvt_satfinite_e4m3x2_f32_41), "h"(_cvt_satfinite_e4m3x2_f32_42));
            vw[0] = _mov_b32_pack_u16x2_40;
            float v0_1 = ((vvalid == 1) ? (vload[4] - vm_reg[4]) * vs_reg[4] : 0.0f);
            float v1_1 = ((vvalid == 1) ? (vload[5] - vm_reg[5]) * vs_reg[5] : 0.0f);
            float v2_1 = ((vvalid == 1) ? (vload[6] - vm_reg[6]) * vs_reg[6] : 0.0f);
            float v3_1 = ((vvalid == 1) ? (vload[7] - vm_reg[7]) * vs_reg[7] : 0.0f);
            uint16_t _cvt_satfinite_e4m3x2_f32_44;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_44) : "f"(v1_1), "f"(v0_1));
            uint16_t _cvt_satfinite_e4m3x2_f32_45;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_45) : "f"(v3_1), "f"(v2_1));
            uint32_t _mov_b32_pack_u16x2_43;
            asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_43) : "h"(_cvt_satfinite_e4m3x2_f32_44), "h"(_cvt_satfinite_e4m3x2_f32_45));
            vw[1] = _mov_b32_pack_u16x2_43;
            reinterpret_cast<int2*>(v8 + ((bh_kv * s_kv_pad + vtok) * 64 + col_e >> 2))[0] = reinterpret_cast<int2*>(vw)[0];
        }
    }
    if (do_q == 1) {
        int q_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + h_q * q_stride_h + col_e;
        alignas(8) float qvals[32];
        float qmax = 0.0f;
        for (int ps_3 = 0; ps_3 < 4; ps_3++) {
            int tok_1 = tok_base + ps_3 * 32 + trow;
            int valid_1 = ((tok_1 < s_q) ? 1 : 0);
            alignas(8) float qload[8];
            if (valid_1 == 1) {
                {
                    const uint4* _vptr_46 = reinterpret_cast<const uint4*>(Q + (q_base + tok_1 * q_stride_s) + 0);
                    uint4 _vld_46[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_46[_blk] = _vptr_46[_blk];
                        uint32_t* _vpairs_46 = reinterpret_cast<uint32_t*>(&_vld_46[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&qload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_46[_pair]) << 16);
                            (&qload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_46[_pair]) & 0xffff0000u);
                        }
                    }
                }
                row_buf[0] = qload[0];
                row_buf[1] = qload[1];
                row_buf[2] = qload[2];
                row_buf[3] = qload[3];
                row_buf[4] = qload[4];
                row_buf[5] = qload[5];
                row_buf[6] = qload[6];
                row_buf[7] = qload[7];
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
            float _shfl_xor_sync_47 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 1);
            tmp[0] = _shfl_xor_sync_47;
            float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 1);
            tmp[1] = _shfl_xor_sync_48;
            float _shfl_xor_sync_49 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 1);
            tmp[2] = _shfl_xor_sync_49;
            float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 1);
            tmp[3] = _shfl_xor_sync_50;
            float _shfl_xor_sync_51 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 1);
            tmp[4] = _shfl_xor_sync_51;
            float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 1);
            tmp[5] = _shfl_xor_sync_52;
            float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 1);
            tmp[6] = _shfl_xor_sync_53;
            float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 1);
            tmp[7] = _shfl_xor_sync_54;
            row_buf[0] = (((sub & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_55 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 2);
            tmp[0] = _shfl_xor_sync_55;
            float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 2);
            tmp[1] = _shfl_xor_sync_56;
            float _shfl_xor_sync_57 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 2);
            tmp[2] = _shfl_xor_sync_57;
            float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 2);
            tmp[3] = _shfl_xor_sync_58;
            float _shfl_xor_sync_59 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 2);
            tmp[4] = _shfl_xor_sync_59;
            float _shfl_xor_sync_60 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 2);
            tmp[5] = _shfl_xor_sync_60;
            float _shfl_xor_sync_61 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 2);
            tmp[6] = _shfl_xor_sync_61;
            float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 2);
            tmp[7] = _shfl_xor_sync_62;
            row_buf[0] = (((sub >> 1 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 1 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 1 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 1 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 1 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 1 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 1 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 1 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, row_buf[0], 4);
            tmp[0] = _shfl_xor_sync_63;
            float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, row_buf[1], 4);
            tmp[1] = _shfl_xor_sync_64;
            float _shfl_xor_sync_65 = __shfl_xor_sync(0xFFFFFFFF, row_buf[2], 4);
            tmp[2] = _shfl_xor_sync_65;
            float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, row_buf[3], 4);
            tmp[3] = _shfl_xor_sync_66;
            float _shfl_xor_sync_67 = __shfl_xor_sync(0xFFFFFFFF, row_buf[4], 4);
            tmp[4] = _shfl_xor_sync_67;
            float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, row_buf[5], 4);
            tmp[5] = _shfl_xor_sync_68;
            float _shfl_xor_sync_69 = __shfl_xor_sync(0xFFFFFFFF, row_buf[6], 4);
            tmp[6] = _shfl_xor_sync_69;
            float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, row_buf[7], 4);
            tmp[7] = _shfl_xor_sync_70;
            row_buf[0] = (((sub >> 2 & 1) == 1) ? tmp[0] - row_buf[0] : row_buf[0] + tmp[0]);
            row_buf[1] = (((sub >> 2 & 1) == 1) ? tmp[1] - row_buf[1] : row_buf[1] + tmp[1]);
            row_buf[2] = (((sub >> 2 & 1) == 1) ? tmp[2] - row_buf[2] : row_buf[2] + tmp[2]);
            row_buf[3] = (((sub >> 2 & 1) == 1) ? tmp[3] - row_buf[3] : row_buf[3] + tmp[3]);
            row_buf[4] = (((sub >> 2 & 1) == 1) ? tmp[4] - row_buf[4] : row_buf[4] + tmp[4]);
            row_buf[5] = (((sub >> 2 & 1) == 1) ? tmp[5] - row_buf[5] : row_buf[5] + tmp[5]);
            row_buf[6] = (((sub >> 2 & 1) == 1) ? tmp[6] - row_buf[6] : row_buf[6] + tmp[6]);
            row_buf[7] = (((sub >> 2 & 1) == 1) ? tmp[7] - row_buf[7] : row_buf[7] + tmp[7]);
            float qv_0 = ((valid_1 == 1) ? row_buf[0] : 0.0f);
            qvals[ps_3 * 8] = qv_0;
            qmax = fmaxf(qmax, fabsf(qv_0));
            float qv_1 = ((valid_1 == 1) ? row_buf[1] : 0.0f);
            qvals[ps_3 * 8 + 1] = qv_1;
            qmax = fmaxf(qmax, fabsf(qv_1));
            float qv_2 = ((valid_1 == 1) ? row_buf[2] : 0.0f);
            qvals[ps_3 * 8 + 2] = qv_2;
            qmax = fmaxf(qmax, fabsf(qv_2));
            float qv_3 = ((valid_1 == 1) ? row_buf[3] : 0.0f);
            qvals[ps_3 * 8 + 3] = qv_3;
            qmax = fmaxf(qmax, fabsf(qv_3));
            float qv_4 = ((valid_1 == 1) ? row_buf[4] : 0.0f);
            qvals[ps_3 * 8 + 4] = qv_4;
            qmax = fmaxf(qmax, fabsf(qv_4));
            float qv_5 = ((valid_1 == 1) ? row_buf[5] : 0.0f);
            qvals[ps_3 * 8 + 5] = qv_5;
            qmax = fmaxf(qmax, fabsf(qv_5));
            float qv_6 = ((valid_1 == 1) ? row_buf[6] : 0.0f);
            qvals[ps_3 * 8 + 6] = qv_6;
            qmax = fmaxf(qmax, fabsf(qv_6));
            float qv_7 = ((valid_1 == 1) ? row_buf[7] : 0.0f);
            qvals[ps_3 * 8 + 7] = qv_7;
            qmax = fmaxf(qmax, fabsf(qv_7));
        }
        for (int stage_2 = 0; stage_2 < 5; stage_2++) {
            float _shfl_xor_sync_71 = __shfl_xor_sync(0xFFFFFFFF, qmax, 16 >> stage_2);
            qmax = fmaxf(qmax, _shfl_xor_sync_71);
        }
        if (lane == 0) {
            amax_part[8 + warp] = qmax;
        }
        __syncthreads();
        qmax = amax_part[8 + (lane & 7)];
        for (int stage_3 = 0; stage_3 < 3; stage_3++) {
            float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, qmax, 4 >> stage_3);
            qmax = fmaxf(qmax, _shfl_xor_sync_72);
        }
        qmax = fmaxf(qmax, 1e-12f);
        float qs = __fdiv_rn(qmax, 448.0f);
        float qinv = __fdiv_rn(448.0f, qmax);
        if (tid == 0) {
            *(reinterpret_cast<float*>(q_scale + (bh_q * num_q_blocks + blk)) + (0)) = qs;
        }
        float qinv_proj = qinv * 1.0f;
        float qinv_res = qinv * 1.0f;
        for (int ps_4 = 0; ps_4 < 4; ps_4++) {
            int tok2_1 = tok_base + ps_4 * 32 + trow;
            int valid2_1 = ((tok2_1 < s_q) ? 1 : 0);
            alignas(8) unsigned int qw[2];
            alignas(8) float qhat[8];
            alignas(8) unsigned int h16_1[4];
            uint16_t p_lo_2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo_2) : "f"(qvals[ps_4 * 8 + 1] * qinv), "f"(qvals[ps_4 * 8] * qinv));
            uint16_t p_hi_2;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi_2) : "f"(qvals[ps_4 * 8 + 3] * qinv), "f"(qvals[ps_4 * 8 + 2] * qinv));
            uint32_t _mov_b32_pack_u16x2_73;
            asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_73) : "h"(p_lo_2), "h"(p_hi_2));
            qw[0] = _mov_b32_pack_u16x2_73;
            uint16_t p_lo_3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo_3) : "f"(qvals[ps_4 * 8 + 4 + 1] * qinv), "f"(qvals[ps_4 * 8 + 4] * qinv));
            uint16_t p_hi_3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi_3) : "f"(qvals[ps_4 * 8 + 4 + 3] * qinv), "f"(qvals[ps_4 * 8 + 4 + 2] * qinv));
            uint32_t _mov_b32_pack_u16x2_74;
            asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_74) : "h"(p_lo_3), "h"(p_hi_3));
            qw[1] = _mov_b32_pack_u16x2_74;
            reinterpret_cast<int2*>(q8 + ((bh_q * s_q_pad + tok2_1) * 64 + col_e >> 2))[0] = reinterpret_cast<int2*>(qw)[0];
        }
    }
}

} // extern "C"
