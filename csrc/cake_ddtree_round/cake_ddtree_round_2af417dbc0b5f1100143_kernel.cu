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


__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cake_ddtree_round_2af417dbc0b5f1100143(unsigned int* __restrict__ qg, unsigned int* __restrict__ k_in, unsigned int* __restrict__ v_in, unsigned int* __restrict__ q_norm, unsigned int* __restrict__ k_norm, float* __restrict__ rope_base, unsigned int* __restrict__ kv, unsigned int* __restrict__ q_out, int rows, int p0, int C, int qg_row_words, int kv_row_words)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    #pragma unroll 1
    for (int wt = bid * 8 + warp; wt < rows * 32; wt += num_bids * 8) {
        int row = wt / 32;
        int slot = wt % 32;
        int pos = p0 + row;
        alignas(8) unsigned int words[4];
        if (slot < 24) {
            {
                uint4 _uv4_0 = *reinterpret_cast<const uint4*>(qg + row * qg_row_words + slot * 256 + lane * 4);
                words[0 + 0] = _uv4_0.x;
                words[0 + 1] = _uv4_0.y;
                words[0 + 2] = _uv4_0.z;
                words[0 + 3] = _uv4_0.w;
            }
            alignas(8) float nr_vals[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals[_pair * 2]))
                    : "r"(words[_pair]));
            }
            alignas(8) unsigned int nr_ww[4];
            {
                uint4 _uv4_1 = *reinterpret_cast<const uint4*>(q_norm + lane * 4);
                nr_ww[0 + 0] = _uv4_1.x;
                nr_ww[0 + 1] = _uv4_1.y;
                nr_ww[0 + 2] = _uv4_1.z;
                nr_ww[0 + 3] = _uv4_1.w;
            }
            alignas(8) float nr_w[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nr_w[_pair * 2]))
                    : "r"(nr_ww[_pair]));
            }
            float nr_ss = 0.0f;
            #pragma unroll
            for (int nr_i = 0; nr_i < 8; nr_i++) {
                nr_ss = __fmaf_rn(nr_vals[nr_i], nr_vals[nr_i], nr_ss);
            }
            #pragma unroll
            for (int nr_bfly = 0; nr_bfly < 5; nr_bfly++) {
                float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, nr_ss, 16 >> nr_bfly);
                nr_ss += _shfl_xor_sync_2;
            }
            float _fdiv_3 = __fdiv_rn(nr_ss, 256.0f);
            float nr_rms;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms) : "f"(_fdiv_3 + 1e-06f));
            #pragma unroll
            for (int nr_j = 0; nr_j < 8; nr_j++) {
                float _fdiv_4 = __fdiv_rn(nr_vals[nr_j], nr_rms);
                nr_vals[nr_j] = mul_f32_rn_noftz(_fdiv_4, nr_w[nr_j]);
            }
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nr_vals[_lp*2 + 0], nr_vals[_lp*2+1 + 0]));
                words[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals[_pair * 2]))
                    : "r"(words[_pair]));
            }
            bool nr_is_rope = lane < 8;
            alignas(8) float nr_rot[16];
            #pragma unroll
            for (int nr_q = 0; nr_q < 4; nr_q++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(rope_base + pos * 64 + nr_q / 2 * 32 + lane % 4 * 8 + nr_q % 2 * 4);
                    nr_rot[nr_q * 4 + 0] = _v4.x;
                    nr_rot[nr_q * 4 + 1] = _v4.y;
                    nr_rot[nr_q * 4 + 2] = _v4.z;
                    nr_rot[nr_q * 4 + 3] = _v4.w;
                }
            }
            float nr_sign = ((lane % 8 < 4) ? -1.0f : 1.0f);
            #pragma unroll
            for (int nr_k = 0; nr_k < 8; nr_k++) {
                float nr_partner = __shfl_xor_sync(0xFFFFFFFF, nr_vals[nr_k], 4);
                float nr_turned;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(nr_turned) : "f"(mul_f32_rn_noftz(nr_vals[nr_k], nr_rot[nr_k])), "f"(nr_sign * mul_f32_rn_noftz(nr_partner, nr_rot[8 + nr_k])));
                nr_vals[nr_k] = ((nr_is_rope) ? nr_turned : nr_vals[nr_k]);
            }
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nr_vals[_lp*2 + 0], nr_vals[_lp*2+1 + 0]));
                words[_lp] = *(uint32_t*)&_h2;
            }
            reinterpret_cast<int4*>(q_out + ((row * 24 + slot) * 128 + lane * 4))[0] = reinterpret_cast<int4*>(words)[0];
        } else if (slot < 28) {
            int head = slot - 24;
            {
                uint4 _uv4_6 = *reinterpret_cast<const uint4*>(k_in + row * kv_row_words + head * 128 + lane * 4);
                words[0 + 0] = _uv4_6.x;
                words[0 + 1] = _uv4_6.y;
                words[0 + 2] = _uv4_6.z;
                words[0 + 3] = _uv4_6.w;
            }
            alignas(8) float nr_vals_1[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals_1[_pair * 2]))
                    : "r"(words[_pair]));
            }
            alignas(8) unsigned int nr_ww_1[4];
            {
                uint4 _uv4_7 = *reinterpret_cast<const uint4*>(k_norm + lane * 4);
                nr_ww_1[0 + 0] = _uv4_7.x;
                nr_ww_1[0 + 1] = _uv4_7.y;
                nr_ww_1[0 + 2] = _uv4_7.z;
                nr_ww_1[0 + 3] = _uv4_7.w;
            }
            alignas(8) float nr_w_1[8];
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nr_w_1[_pair * 2]))
                    : "r"(nr_ww_1[_pair]));
            }
            float nr_ss_1 = 0.0f;
            #pragma unroll
            for (int nr_i_1 = 0; nr_i_1 < 8; nr_i_1++) {
                nr_ss_1 = __fmaf_rn(nr_vals_1[nr_i_1], nr_vals_1[nr_i_1], nr_ss_1);
            }
            #pragma unroll
            for (int nr_bfly_1 = 0; nr_bfly_1 < 5; nr_bfly_1++) {
                float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, nr_ss_1, 16 >> nr_bfly_1);
                nr_ss_1 += _shfl_xor_sync_8;
            }
            float _fdiv_9 = __fdiv_rn(nr_ss_1, 256.0f);
            float nr_rms_1;
            asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(nr_rms_1) : "f"(_fdiv_9 + 1e-06f));
            #pragma unroll
            for (int nr_j_1 = 0; nr_j_1 < 8; nr_j_1++) {
                float _fdiv_10 = __fdiv_rn(nr_vals_1[nr_j_1], nr_rms_1);
                nr_vals_1[nr_j_1] = mul_f32_rn_noftz(_fdiv_10, nr_w_1[nr_j_1]);
            }
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nr_vals_1[_lp*2 + 0], nr_vals_1[_lp*2+1 + 0]));
                words[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int _pair = 0; _pair < 4; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&nr_vals_1[_pair * 2]))
                    : "r"(words[_pair]));
            }
            bool nr_is_rope_1 = lane < 8;
            alignas(8) float nr_rot_1[16];
            #pragma unroll
            for (int nr_q_1 = 0; nr_q_1 < 4; nr_q_1++) {
                {
                    float4 _v4 = *reinterpret_cast<const float4*>(rope_base + pos * 64 + nr_q_1 / 2 * 32 + lane % 4 * 8 + nr_q_1 % 2 * 4);
                    nr_rot_1[nr_q_1 * 4 + 0] = _v4.x;
                    nr_rot_1[nr_q_1 * 4 + 1] = _v4.y;
                    nr_rot_1[nr_q_1 * 4 + 2] = _v4.z;
                    nr_rot_1[nr_q_1 * 4 + 3] = _v4.w;
                }
            }
            float nr_sign_1 = ((lane % 8 < 4) ? -1.0f : 1.0f);
            #pragma unroll
            for (int nr_k_1 = 0; nr_k_1 < 8; nr_k_1++) {
                float nr_partner_1 = __shfl_xor_sync(0xFFFFFFFF, nr_vals_1[nr_k_1], 4);
                float nr_turned_1;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(nr_turned_1) : "f"(mul_f32_rn_noftz(nr_vals_1[nr_k_1], nr_rot_1[nr_k_1])), "f"(nr_sign_1 * mul_f32_rn_noftz(nr_partner_1, nr_rot_1[8 + nr_k_1])));
                nr_vals_1[nr_k_1] = ((nr_is_rope_1) ? nr_turned_1 : nr_vals_1[nr_k_1]);
            }
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(nr_vals_1[_lp*2 + 0], nr_vals_1[_lp*2+1 + 0]));
                words[_lp] = *(uint32_t*)&_h2;
            }
            reinterpret_cast<int4*>(kv + ((head * C + pos) * 128 + lane * 4))[0] = reinterpret_cast<int4*>(words)[0];
        } else {
            int vhead = slot - 28;
            {
                uint4 _uv4_12 = *reinterpret_cast<const uint4*>(v_in + row * kv_row_words + vhead * 128 + lane * 4);
                words[0 + 0] = _uv4_12.x;
                words[0 + 1] = _uv4_12.y;
                words[0 + 2] = _uv4_12.z;
                words[0 + 3] = _uv4_12.w;
            }
            reinterpret_cast<int4*>(kv + (((4 + vhead) * C + pos) * 128 + lane * 4))[0] = reinterpret_cast<int4*>(words)[0];
        }
    }
}

} // extern "C"
