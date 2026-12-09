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


__device__ __forceinline__ __half2 __as_f16x2(unsigned int v) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __half2(raw);
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_5fedbe46da902830eb8f(__nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ K, __nv_bfloat16* __restrict__ V, float* __restrict__ mean_k, float* __restrict__ v_scale, float* __restrict__ v_mean_in, float* __restrict__ B_rot, unsigned int* __restrict__ q8, unsigned int* __restrict__ qc8, unsigned int* __restrict__ k8, unsigned int* __restrict__ kc8, unsigned int* __restrict__ vt8, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_mean_scaled, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int num_live_kv_blocks, int num_kv_slabs, int is_varlen, int q_stride_b, int q_stride_s, int q_stride_h, int k_stride_b, int k_stride_s, int k_stride_h, int v_stride_b, int v_stride_s, int v_stride_h)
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
    unsigned int* bt_smem = reinterpret_cast<unsigned int*>(smem_raw + 1088);
    const int bt_addr = smem + 1088;
    unsigned int* hat_smem = reinterpret_cast<unsigned int*>(smem_raw + 5696);
    const int hat_addr = smem + 5696;
    unsigned int* del_smem = reinterpret_cast<unsigned int*>(smem_raw + 24128);
    const int del_addr = smem + 24128;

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
    int col_u32 = col_e >> 1;
    float sgn_hi = (((105 >> sub & 1) == 1) ? -1.0f : 1.0f);
    int s_q_pad = num_q_blocks * 128;
    int s_kv_pad = num_kv_blocks * 128;
    int tok_base = blk * 128;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int b_head_off = bh_kv * 2048;
    #pragma unroll 1
    for (int bi = 0; bi < 4; bi++) {
        int lin = tid + bi * 256;
        int cm = lin / 32;
        int dp = lin % 32;
        float b0 = B_rot[b_head_off + 2 * dp * 32 + cm];
        float b1 = B_rot[b_head_off + (2 * dp + 1) * 32 + cm];
        uint32_t _cvt_rn_f16x2_f32_0;
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_0) : "f"(b1), "f"(b0));
        bt_smem[cm * 36 + dp] = _cvt_rn_f16x2_f32_0;
    }
    __syncthreads();
    alignas(8) float tmp[8];
    alignas(8) float row_buf[8];
    if (do_kv == 1) {
        if (tid < 64) {
            float vs_val = v_scale[bh_kv * 64 + tid];
            vs_smem[tid] = vs_val;
            float vm_val = ((blk < num_live_kv_blocks) ? v_mean_in[(bh_kv * num_live_kv_blocks + blk) * 64 + tid] : 0.0f);
            vm_smem[tid] = vm_val;
            float _fdiv_1 = __fdiv_rn(vm_val, vs_val);
            *(reinterpret_cast<float*>(v_mean_scaled + ((bh_kv * num_kv_blocks + blk) * 64 + tid)) + (0)) = _fdiv_1;
        }
        __syncthreads();
        alignas(8) float mk[8];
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
            for (int e = 0; e < 4; e++) {
                mk[quad * 4 + e] = mload[e];
            }
        }
        int k_base = ((is_varlen != 0) ? kv_start * k_stride_s : batch * k_stride_b) + h_kv * k_stride_h + col_e;
        alignas(8) float kvals[32];
        float kmax = 0.0f;
        #pragma unroll
        for (int ps = 0; ps < 4; ps++) {
            int tok = tok_base + ps * 32 + trow;
            int valid = ((tok < s_kv) ? 1 : 0);
            alignas(8) float kload[8];
            if (valid == 1) {
                {
                    const uint4* _vptr_3 = reinterpret_cast<const uint4*>(K + (k_base + tok * k_stride_s) + 0);
                    uint4 _vld_3[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_3[_blk] = _vptr_3[_blk];
                        uint32_t* _vpairs_3 = reinterpret_cast<uint32_t*>(&_vld_3[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&kload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_3[_pair]) << 16);
                            (&kload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_3[_pair]) & 0xffff0000u);
                        }
                    }
                }
                #pragma unroll
                for (int e_1 = 0; e_1 < 8; e_1++) {
                    float _sub_4;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_4) : "f"(kload[e_1]), "f"(mk[e_1]));
                    row_buf[e_1] = _sub_4;
                }
            } else {
                #pragma unroll
                for (int e_2 = 0; e_2 < 8; e_2++) {
                    row_buf[e_2] = 0.0f;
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
            for (int e_3 = 0; e_3 < 8; e_3++) {
                float kv = ((valid == 1) ? row_buf[e_3] : 0.0f);
                kvals[ps * 8 + e_3] = kv;
                kmax = fmaxf(kmax, fabsf(kv));
            }
        }
        #pragma unroll
        for (int stage = 0; stage < 5; stage++) {
            float _shfl_xor_sync_5 = __shfl_xor_sync(0xFFFFFFFF, kmax, 16 >> stage);
            kmax = fmaxf(kmax, _shfl_xor_sync_5);
        }
        if (lane == 0) {
            amax_part[warp] = kmax;
        }
        __syncthreads();
        kmax = amax_part[lane & 7];
        #pragma unroll
        for (int stage_1 = 0; stage_1 < 3; stage_1++) {
            float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, kmax, 4 >> stage_1);
            kmax = fmaxf(kmax, _shfl_xor_sync_6);
        }
        kmax = fmaxf(kmax, 1e-12f);
        float ks = __fdiv_rn(kmax, 448.0f);
        float kinv = __fdiv_rn(448.0f, kmax);
        if (tid == 0) {
            *(reinterpret_cast<float*>(k_scale + (bh_kv * num_kv_blocks + blk)) + (0)) = ks;
        }
        int slab = blk / 2;
        int sub_tile = blk % 2;
        #pragma unroll
        for (int ps_1 = 0; ps_1 < 4; ps_1++) {
            int row_l = ps_1 * 32 + trow;
            int tok2 = tok_base + row_l;
            int valid2 = ((tok2 < s_kv) ? 1 : 0);
            alignas(8) unsigned int kw[2];
            int smem_off = row_l * 36 + col_u32;
            #pragma unroll
            for (int w = 0; w < 2; w++) {
                float x0 = kvals[ps_1 * 8 + 4 * w] * kinv;
                float x1 = kvals[ps_1 * 8 + 4 * w + 1] * kinv;
                float x2 = kvals[ps_1 * 8 + 4 * w + 2] * kinv;
                float x3 = kvals[ps_1 * 8 + 4 * w + 3] * kinv;
                uint16_t p_lo;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo) : "f"(x1), "f"(x0));
                uint16_t p_hi;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi) : "f"(x3), "f"(x2));
                uint32_t word;
                asm("mov.b32 %0, {%1, %2};" : "=r"(word) : "h"(p_lo), "h"(p_hi));
                kw[w] = word;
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
                hat_smem[smem_off + 2 * w] = ((valid2 == 1) ? h_lo : 0);
                hat_smem[smem_off + 2 * w + 1] = ((valid2 == 1) ? h_hi : 0);
                del_smem[smem_off + 2 * w] = ((valid2 == 1) ? d_lo : 0);
                del_smem[smem_off + 2 * w + 1] = ((valid2 == 1) ? d_hi : 0);
            }
            int k64_slab = blk >> 1;
            int k64_sub = blk & 1;
            int k8_word = (bh_kv * (s_kv_pad >> 1) + k64_slab * 128 + row_l) * 32 + k64_sub * 16 + (col_e >> 2);
            reinterpret_cast<int2*>(k8 + k8_word)[0] = reinterpret_cast<int2*>(kw)[0];
        }
        __syncthreads();
        int kc_base_word = (bh_kv * num_kv_slabs * 128 + slab * 128) * 32 + sub_tile * 16;
        int gid = lane >> 2;
        int tid4 = lane & 3;
        int row0 = warp * 16 + gid;
        int row1 = row0 + 8;
        unsigned int a_row_byte = (unsigned int)(((warp * 16 + (lane & 15)) * 36 + (lane >> 4) * 4) * 4);
        int b_lane_off = (((lane >> 4) * 8 + (lane & 7)) * 36 + (lane >> 3 & 1) * 4) * 4;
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
            alignas(8) unsigned int a_hat[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_hat[0]), "=r"(a_hat[1]), "=r"(a_hat[2]), "=r"(a_hat[3])
                : "r"(hat_addr + a_row_byte + k_byte)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[0]), "+f"(acc_hat[1]), "+f"(acc_hat[2]), "+f"(acc_hat[3])
                : "r"(a_hat[0]), "r"(a_hat[1]), "r"(a_hat[2]), "r"(a_hat[3]), "r"(b_frag[0]), "r"(b_frag[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[4]), "+f"(acc_hat[(4) + 1]), "+f"(acc_hat[(4) + 2]), "+f"(acc_hat[(4) + 3])
                : "r"(a_hat[0]), "r"(a_hat[1]), "r"(a_hat[2]), "r"(a_hat[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[8]), "+f"(acc_hat[(8) + 1]), "+f"(acc_hat[(8) + 2]), "+f"(acc_hat[(8) + 3])
                : "r"(a_hat[0]), "r"(a_hat[1]), "r"(a_hat[2]), "r"(a_hat[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat[12]), "+f"(acc_hat[(12) + 1]), "+f"(acc_hat[(12) + 2]), "+f"(acc_hat[(12) + 3])
                : "r"(a_hat[0]), "r"(a_hat[1]), "r"(a_hat[2]), "r"(a_hat[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
            alignas(8) unsigned int a_del[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_del[0]), "=r"(a_del[1]), "=r"(a_del[2]), "=r"(a_del[3])
                : "r"(del_addr + a_row_byte + k_byte)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[0]), "+f"(acc_del[1]), "+f"(acc_del[2]), "+f"(acc_del[3])
                : "r"(a_del[0]), "r"(a_del[1]), "r"(a_del[2]), "r"(a_del[3]), "r"(b_frag[0]), "r"(b_frag[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[4]), "+f"(acc_del[(4) + 1]), "+f"(acc_del[(4) + 2]), "+f"(acc_del[(4) + 3])
                : "r"(a_del[0]), "r"(a_del[1]), "r"(a_del[2]), "r"(a_del[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[8]), "+f"(acc_del[(8) + 1]), "+f"(acc_del[(8) + 2]), "+f"(acc_del[(8) + 3])
                : "r"(a_del[0]), "r"(a_del[1]), "r"(a_del[2]), "r"(a_del[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del[12]), "+f"(acc_del[(12) + 1]), "+f"(acc_del[(12) + 2]), "+f"(acc_del[(12) + 3])
                : "r"(a_del[0]), "r"(a_del[1]), "r"(a_del[2]), "r"(a_del[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]));
        }
        int off0_first = kc_base_word + row0 * 32 + (tid4 >> 1);
        int off1_first = kc_base_word + row1 * 32 + (tid4 >> 1);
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
                unsigned int w_first_0 = wh0;
                unsigned int w_first_1 = wh1;
                unsigned int w_sec_0 = wd0;
                unsigned int w_sec_1 = wd1;
                *(reinterpret_cast<unsigned int*>(kc8 + (off0_first + nt * 2)) + (0)) = w_first_0;
                *(reinterpret_cast<unsigned int*>(kc8 + (off1_first + nt * 2)) + (0)) = w_first_1;
                *(reinterpret_cast<unsigned int*>(kc8 + (off0_first + 8 + nt * 2)) + (0)) = w_sec_0;
                *(reinterpret_cast<unsigned int*>(kc8 + (off1_first + 8 + nt * 2)) + (0)) = w_sec_1;
            }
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
            for (int e_4 = 0; e_4 < 16; e_4++) {
                vm_c[e_4] = vm_smem[cg * 16 + e_4];
                float _rcp_7 = __frcp_rn(vs_smem[cg * 16 + e_4]);
                vs_inv[e_4] = _rcp_7;
            }
            int v_base = ((is_varlen != 0) ? kv_start * v_stride_s : batch * v_stride_b) + h_kv * v_stride_h + cg * 16;
            alignas(8) float vq[64];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int key_local = chunk * 32 + half * 16 + (i >> 1) * 8 + 2 * t4 + (i & 1);
                int vtok = tok_base + key_local;
                int vvalid = ((vtok < s_kv) ? 1 : 0);
                alignas(8) float vload[16];
                if (vvalid == 1) {
                    {
                        const uint4* _vptr_8 = reinterpret_cast<const uint4*>(V + (v_base + vtok * v_stride_s) + 0);
                        uint4 _vld_8[2];
                        #pragma unroll
                        for (int _blk = 0; _blk < 2; _blk++) {
                            _vld_8[_blk] = _vptr_8[_blk];
                            uint32_t* _vpairs_8 = reinterpret_cast<uint32_t*>(&_vld_8[_blk]);
                            #pragma unroll
                            for (int _pair = 0; _pair < 4; _pair++) {
                                (&vload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_8[_pair]) << 16);
                                (&vload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_8[_pair]) & 0xffff0000u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int e_5 = 0; e_5 < 16; e_5++) {
                        vq[i * 16 + e_5] = (vload[e_5] - vm_c[e_5]) * vs_inv[e_5];
                    }
                } else {
                    #pragma unroll
                    for (int e_6 = 0; e_6 < 16; e_6++) {
                        vq[i * 16 + e_6] = 0.0f;
                    }
                }
            }
            int vt_word = (bh_kv * 64 + cg * 16) * s_kv_pad + tok_base + chunk * 32 + half * 16 + 4 * t4 >> 2;
            #pragma unroll
            for (int e_7 = 0; e_7 < 16; e_7++) {
                uint16_t _cvt_satfinite_e4m3x2_f32_9;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_9) : "f"(vq[16 + e_7]), "f"(vq[e_7]));
                uint16_t _cvt_satfinite_e4m3x2_f32_10;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_10) : "f"(vq[48 + e_7]), "f"(vq[32 + e_7]));
                uint32_t w_v;
                asm("mov.b32 %0, {%1, %2};" : "=r"(w_v) : "h"(_cvt_satfinite_e4m3x2_f32_9), "h"(_cvt_satfinite_e4m3x2_f32_10));
                *(reinterpret_cast<unsigned int*>(vt8 + (vt_word + e_7 * (s_kv_pad >> 2))) + (0)) = w_v;
            }
        }
    }
    if (do_q == 1) {
        int q_base = ((is_varlen != 0) ? q_start * q_stride_s : batch * q_stride_b) + h_q * q_stride_h + col_e;
        alignas(8) float qvals[32];
        float qmax = 0.0f;
        #pragma unroll
        for (int ps_2 = 0; ps_2 < 4; ps_2++) {
            int tok_1 = tok_base + ps_2 * 32 + trow;
            int valid_1 = ((tok_1 < s_q) ? 1 : 0);
            alignas(8) float qload[8];
            if (valid_1 == 1) {
                {
                    const uint4* _vptr_11 = reinterpret_cast<const uint4*>(Q + (q_base + tok_1 * q_stride_s) + 0);
                    uint4 _vld_11[1];
                    #pragma unroll
                    for (int _blk = 0; _blk < 1; _blk++) {
                        _vld_11[_blk] = _vptr_11[_blk];
                        uint32_t* _vpairs_11 = reinterpret_cast<uint32_t*>(&_vld_11[_blk]);
                        #pragma unroll
                        for (int _pair = 0; _pair < 4; _pair++) {
                            (&qload[0 + _blk * 8 + _pair * 2])[0] = __uint_as_float(static_cast<uint32_t>(_vpairs_11[_pair]) << 16);
                            (&qload[0 + _blk * 8 + _pair * 2])[1] = __uint_as_float(static_cast<uint32_t>(_vpairs_11[_pair]) & 0xffff0000u);
                        }
                    }
                }
                #pragma unroll
                for (int e_8 = 0; e_8 < 8; e_8++) {
                    row_buf[e_8] = qload[e_8];
                }
            } else {
                #pragma unroll
                for (int e_9 = 0; e_9 < 8; e_9++) {
                    row_buf[e_9] = 0.0f;
                }
            }
            #pragma unroll
            for (int ix_2 = 0; ix_2 < 8; ix_2++) {
                float sgn_lo_1 = (((46290 >> ix_2 & 1) == 1) ? -0.125f : 0.125f);
                row_buf[ix_2] = row_buf[ix_2] * (sgn_hi * sgn_lo_1);
            }
            #pragma unroll
            for (int sb_1 = 0; sb_1 < 3; sb_1++) {
                int step_1 = 1 << sb_1;
                #pragma unroll
                for (int ix_3 = 0; ix_3 < 8; ix_3++) {
                    tmp[ix_3] = (((ix_3 & step_1) != 0) ? row_buf[ix_3 ^ step_1] - row_buf[ix_3] : row_buf[ix_3] + row_buf[ix_3 ^ step_1]);
                }
                #pragma unroll
                for (int k1_2 = 0; k1_2 < 8; k1_2++) {
                    row_buf[k1_2] = tmp[k1_2];
                }
            }
            #pragma unroll
            for (int k_1 = 0; k_1 < 3; k_1++) {
                int delta_1 = 1 << k_1;
                int neg_1 = sub >> k_1 & 1;
                #pragma unroll
                for (int k1_3 = 0; k1_3 < 8; k1_3++) {
                    float t_val_1 = __shfl_xor_sync(0xFFFFFFFF, row_buf[k1_3], delta_1);
                    row_buf[k1_3] = ((neg_1 == 1) ? t_val_1 - row_buf[k1_3] : row_buf[k1_3] + t_val_1);
                }
            }
            #pragma unroll
            for (int e_10 = 0; e_10 < 8; e_10++) {
                float qv = ((valid_1 == 1) ? row_buf[e_10] : 0.0f);
                qvals[ps_2 * 8 + e_10] = qv;
                qmax = fmaxf(qmax, fabsf(qv));
            }
        }
        #pragma unroll
        for (int stage_2 = 0; stage_2 < 5; stage_2++) {
            float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, qmax, 16 >> stage_2);
            qmax = fmaxf(qmax, _shfl_xor_sync_12);
        }
        if (lane == 0) {
            amax_part[8 + warp] = qmax;
        }
        __syncthreads();
        qmax = amax_part[8 + (lane & 7)];
        #pragma unroll
        for (int stage_3 = 0; stage_3 < 3; stage_3++) {
            float _shfl_xor_sync_13 = __shfl_xor_sync(0xFFFFFFFF, qmax, 4 >> stage_3);
            qmax = fmaxf(qmax, _shfl_xor_sync_13);
        }
        qmax = fmaxf(qmax, 1e-12f);
        float qs = __fdiv_rn(qmax, 448.0f);
        float qinv = __fdiv_rn(448.0f, qmax);
        if (tid == 0) {
            *(reinterpret_cast<float*>(q_scale + (bh_q * num_q_blocks + blk)) + (0)) = qs;
        }
        int qc_words = 16;
        #pragma unroll
        for (int ps_3 = 0; ps_3 < 4; ps_3++) {
            int row_l_1 = ps_3 * 32 + trow;
            int tok2_1 = tok_base + row_l_1;
            int valid2_1 = ((tok2_1 < s_q) ? 1 : 0);
            alignas(8) unsigned int qw[2];
            int smem_off_1 = row_l_1 * 36 + col_u32;
            #pragma unroll
            for (int w_1 = 0; w_1 < 2; w_1++) {
                float x0_1 = qvals[ps_3 * 8 + 4 * w_1] * qinv;
                float x1_1 = qvals[ps_3 * 8 + 4 * w_1 + 1] * qinv;
                float x2_1 = qvals[ps_3 * 8 + 4 * w_1 + 2] * qinv;
                float x3_1 = qvals[ps_3 * 8 + 4 * w_1 + 3] * qinv;
                uint16_t p_lo_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_lo_1) : "f"(x1_1), "f"(x0_1));
                uint16_t p_hi_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p_hi_1) : "f"(x3_1), "f"(x2_1));
                uint32_t word_1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(word_1) : "h"(p_lo_1), "h"(p_hi_1));
                qw[w_1] = word_1;
                uint32_t h_lo_1;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_lo_1) : "h"((uint16_t)((uint16_t)(word_1 & 65535))));
                uint32_t h_hi_1;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h_hi_1) : "h"((uint16_t)((uint16_t)(word_1 >> 16))));
                float2 f_lo_1 = __half22float2(__as_f16x2(h_lo_1));
                float2 f_hi_1 = __half22float2(__as_f16x2(h_hi_1));
                uint32_t d_lo_1;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d_lo_1) : "f"(x1_1 - f_lo_1.y), "f"(x0_1 - f_lo_1.x));
                uint32_t d_hi_1;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d_hi_1) : "f"(x3_1 - f_hi_1.y), "f"(x2_1 - f_hi_1.x));
                hat_smem[smem_off_1 + 2 * w_1] = ((valid2_1 == 1) ? h_lo_1 : 0);
                hat_smem[smem_off_1 + 2 * w_1 + 1] = ((valid2_1 == 1) ? h_hi_1 : 0);
                del_smem[smem_off_1 + 2 * w_1] = ((valid2_1 == 1) ? d_lo_1 : 0);
                del_smem[smem_off_1 + 2 * w_1 + 1] = ((valid2_1 == 1) ? d_hi_1 : 0);
            }
            int q64_half = ps_3 >> 1;
            int q64_row = (ps_3 & 1) * 32 + trow;
            int q8_word = (bh_q * (s_q_pad >> 1) + blk * 64 + q64_row) * 32 + q64_half * 16 + (col_e >> 2);
            reinterpret_cast<int2*>(q8 + q8_word)[0] = reinterpret_cast<int2*>(qw)[0];
        }
        __syncthreads();
        int qc_base_word = (bh_q * s_q_pad + tok_base) * qc_words;
        int gid_1 = lane >> 2;
        int tid4_1 = lane & 3;
        int row0_1 = warp * 16 + gid_1;
        int row1_1 = row0_1 + 8;
        unsigned int a_row_byte_1 = (unsigned int)(((warp * 16 + (lane & 15)) * 36 + (lane >> 4) * 4) * 4);
        int b_lane_off_1 = (((lane >> 4) * 8 + (lane & 7)) * 36 + (lane >> 3 & 1) * 4) * 4;
        alignas(8) float acc_hat_1[16];
        alignas(8) float acc_del_1[16];
        #pragma unroll
        for (int z_1 = 0; z_1 < 16; z_1++) {
            acc_hat_1[z_1] = 0.0f;
            acc_del_1[z_1] = 0.0f;
        }
        #pragma unroll 2
        for (int k16_1 = 0; k16_1 < 4; k16_1++) {
            unsigned int k_byte_1 = (unsigned int)(k16_1 * 32);
            alignas(8) unsigned int b_frag_1[8];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b_frag_1[0]), "=r"(b_frag_1[1]), "=r"(b_frag_1[2]), "=r"(b_frag_1[3])
                : "r"(bt_addr + (unsigned int)b_lane_off_1 + k_byte_1)
                : "memory");
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(b_frag_1[4]), "=r"(b_frag_1[5]), "=r"(b_frag_1[6]), "=r"(b_frag_1[7])
                : "r"(bt_addr + (unsigned int)(2304 + b_lane_off_1) + k_byte_1)
                : "memory");
            alignas(8) unsigned int a_hat_1[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_hat_1[0]), "=r"(a_hat_1[1]), "=r"(a_hat_1[2]), "=r"(a_hat_1[3])
                : "r"(hat_addr + a_row_byte_1 + k_byte_1)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat_1[0]), "+f"(acc_hat_1[1]), "+f"(acc_hat_1[2]), "+f"(acc_hat_1[3])
                : "r"(a_hat_1[0]), "r"(a_hat_1[1]), "r"(a_hat_1[2]), "r"(a_hat_1[3]), "r"(b_frag_1[0]), "r"(b_frag_1[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat_1[4]), "+f"(acc_hat_1[(4) + 1]), "+f"(acc_hat_1[(4) + 2]), "+f"(acc_hat_1[(4) + 3])
                : "r"(a_hat_1[0]), "r"(a_hat_1[1]), "r"(a_hat_1[2]), "r"(a_hat_1[3]), "r"(b_frag_1[2]), "r"(b_frag_1[(2) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat_1[8]), "+f"(acc_hat_1[(8) + 1]), "+f"(acc_hat_1[(8) + 2]), "+f"(acc_hat_1[(8) + 3])
                : "r"(a_hat_1[0]), "r"(a_hat_1[1]), "r"(a_hat_1[2]), "r"(a_hat_1[3]), "r"(b_frag_1[4]), "r"(b_frag_1[(4) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_hat_1[12]), "+f"(acc_hat_1[(12) + 1]), "+f"(acc_hat_1[(12) + 2]), "+f"(acc_hat_1[(12) + 3])
                : "r"(a_hat_1[0]), "r"(a_hat_1[1]), "r"(a_hat_1[2]), "r"(a_hat_1[3]), "r"(b_frag_1[6]), "r"(b_frag_1[(6) + 1]));
            alignas(8) unsigned int a_del_1[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a_del_1[0]), "=r"(a_del_1[1]), "=r"(a_del_1[2]), "=r"(a_del_1[3])
                : "r"(del_addr + a_row_byte_1 + k_byte_1)
                : "memory");
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del_1[0]), "+f"(acc_del_1[1]), "+f"(acc_del_1[2]), "+f"(acc_del_1[3])
                : "r"(a_del_1[0]), "r"(a_del_1[1]), "r"(a_del_1[2]), "r"(a_del_1[3]), "r"(b_frag_1[0]), "r"(b_frag_1[1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del_1[4]), "+f"(acc_del_1[(4) + 1]), "+f"(acc_del_1[(4) + 2]), "+f"(acc_del_1[(4) + 3])
                : "r"(a_del_1[0]), "r"(a_del_1[1]), "r"(a_del_1[2]), "r"(a_del_1[3]), "r"(b_frag_1[2]), "r"(b_frag_1[(2) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del_1[8]), "+f"(acc_del_1[(8) + 1]), "+f"(acc_del_1[(8) + 2]), "+f"(acc_del_1[(8) + 3])
                : "r"(a_del_1[0]), "r"(a_del_1[1]), "r"(a_del_1[2]), "r"(a_del_1[3]), "r"(b_frag_1[4]), "r"(b_frag_1[(4) + 1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc_del_1[12]), "+f"(acc_del_1[(12) + 1]), "+f"(acc_del_1[(12) + 2]), "+f"(acc_del_1[(12) + 3])
                : "r"(a_del_1[0]), "r"(a_del_1[1]), "r"(a_del_1[2]), "r"(a_del_1[3]), "r"(b_frag_1[6]), "r"(b_frag_1[(6) + 1]));
        }
        int off0_first_1 = qc_base_word + row0_1 * qc_words + (tid4_1 >> 1);
        int off1_first_1 = qc_base_word + row1_1 * qc_words + (tid4_1 >> 1);
        #pragma unroll
        for (int nt_1 = 0; nt_1 < 4; nt_1++) {
            uint16_t h0_p_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0_p_1) : "f"(acc_hat_1[4 * nt_1 + 1] * 0.0625f), "f"(acc_hat_1[4 * nt_1] * 0.0625f));
            uint16_t h1_p_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1_p_1) : "f"(acc_hat_1[4 * nt_1 + 3] * 0.0625f), "f"(acc_hat_1[4 * nt_1 + 2] * 0.0625f));
            uint16_t d0_p_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d0_p_1) : "f"(acc_del_1[4 * nt_1 + 1] * 16.0f), "f"(acc_del_1[4 * nt_1] * 16.0f));
            uint16_t d1_p_1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d1_p_1) : "f"(acc_del_1[4 * nt_1 + 3] * 16.0f), "f"(acc_del_1[4 * nt_1 + 2] * 16.0f));
            unsigned int h0_peer_1 = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)h0_p_1, 1);
            unsigned int h1_peer_1 = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)h1_p_1, 1);
            unsigned int d0_peer_1 = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)d0_p_1, 1);
            unsigned int d1_peer_1 = __shfl_xor_sync(0xFFFFFFFF, (unsigned int)d1_p_1, 1);
            if ((tid4_1 & 1) == 0) {
                uint32_t wh0_1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wh0_1) : "h"(h0_p_1), "h"((uint16_t)h0_peer_1));
                uint32_t wh1_1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wh1_1) : "h"(h1_p_1), "h"((uint16_t)h1_peer_1));
                uint32_t wd0_1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wd0_1) : "h"(d0_p_1), "h"((uint16_t)d0_peer_1));
                uint32_t wd1_1;
                asm("mov.b32 %0, {%1, %2};" : "=r"(wd1_1) : "h"(d1_p_1), "h"((uint16_t)d1_peer_1));
                unsigned int w_first_0_1 = wd0_1;
                unsigned int w_first_1_1 = wd1_1;
                unsigned int w_sec_0_1 = wh0_1;
                unsigned int w_sec_1_1 = wh1_1;
                *(reinterpret_cast<unsigned int*>(qc8 + (off0_first_1 + nt_1 * 2)) + (0)) = w_first_0_1;
                *(reinterpret_cast<unsigned int*>(qc8 + (off1_first_1 + nt_1 * 2)) + (0)) = w_first_1_1;
                *(reinterpret_cast<unsigned int*>(qc8 + (off0_first_1 + 8 + nt_1 * 2)) + (0)) = w_sec_0_1;
                *(reinterpret_cast<unsigned int*>(qc8 + (off1_first_1 + 8 + nt_1 * 2)) + (0)) = w_sec_1_1;
            }
        }
    }
}

} // extern "C"
