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
kernel_cake_ddtree_round_a4da8cb5f4ed30fd61af(unsigned int* __restrict__ qkv, unsigned int* __restrict__ conv_w, unsigned int* __restrict__ conv_state, unsigned int* __restrict__ q_out, unsigned int* __restrict__ k_out, unsigned int* __restrict__ v_out, int rows, int qkv_row_words)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;


    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // === Task calls (declaration order) ===
    int tile = bid / 5;
    int cg = bid % 5 * 256 + tid;
    if (tile * 32 < rows) {
        int t0 = tile * 32;
        int t1 = t0 + 32;
        if (t1 > rows) {
            t1 = rows;
        }
        alignas(8) unsigned int ww[16];
        #pragma unroll
        for (int h = 0; h < 4; h++) {
            {
                uint4 _uv4_0 = *reinterpret_cast<const uint4*>(conv_w + cg * 16 + h * 4);
                ww[h * 4 + 0] = _uv4_0.x;
                ww[h * 4 + 1] = _uv4_0.y;
                ww[h * 4 + 2] = _uv4_0.z;
                ww[h * 4 + 3] = _uv4_0.w;
            }
        }
        alignas(8) float wv[32];
        #pragma unroll
        for (int _pair = 0; _pair < 16; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&wv[_pair * 2]))
                : "r"(ww[_pair]));
        }
        alignas(8) float h0[8];
        alignas(8) float h1[8];
        alignas(8) float h2[8];
        alignas(8) unsigned int sw[16];
        if (tile == 0) {
            #pragma unroll
            for (int h_1 = 0; h_1 < 4; h_1++) {
                {
                    uint4 _uv4_1 = *reinterpret_cast<const uint4*>(conv_state + cg * 16 + h_1 * 4);
                    sw[h_1 * 4 + 0] = _uv4_1.x;
                    sw[h_1 * 4 + 1] = _uv4_1.y;
                    sw[h_1 * 4 + 2] = _uv4_1.z;
                    sw[h_1 * 4 + 3] = _uv4_1.w;
                }
            }
            alignas(8) float sv[32];
            #pragma unroll
            for (int _pair = 0; _pair < 16; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&sv[_pair * 2]))
                    : "r"(sw[_pair]));
            }
            #pragma unroll
            for (int ch = 0; ch < 8; ch++) {
                h0[ch] = sv[ch * 4 + 1];
                h1[ch] = sv[ch * 4 + 2];
                h2[ch] = sv[ch * 4 + 3];
            }
        } else {
            alignas(8) unsigned int lr_w[4];
            {
                uint4 _uv4_2 = *reinterpret_cast<const uint4*>(qkv + (t0 - 3) * qkv_row_words + cg * 4);
                lr_w[0 + 0] = _uv4_2.x;
                lr_w[0 + 1] = _uv4_2.y;
                lr_w[0 + 2] = _uv4_2.z;
                lr_w[0 + 3] = _uv4_2.w;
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
                    : "=l"(*reinterpret_cast<unsigned long long*>(&h0[_pair * 2]))
                    : "r"(lr_w[_pair]));
            }
            alignas(8) unsigned int lr_w_0[4];
            {
                uint4 _uv4_3 = *reinterpret_cast<const uint4*>(qkv + (t0 - 2) * qkv_row_words + cg * 4);
                lr_w_0[0 + 0] = _uv4_3.x;
                lr_w_0[0 + 1] = _uv4_3.y;
                lr_w_0[0 + 2] = _uv4_3.z;
                lr_w_0[0 + 3] = _uv4_3.w;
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
                    : "=l"(*reinterpret_cast<unsigned long long*>(&h1[_pair * 2]))
                    : "r"(lr_w_0[_pair]));
            }
            alignas(8) unsigned int lr_w_1[4];
            {
                uint4 _uv4_4 = *reinterpret_cast<const uint4*>(qkv + (t0 - 1) * qkv_row_words + cg * 4);
                lr_w_1[0 + 0] = _uv4_4.x;
                lr_w_1[0 + 1] = _uv4_4.y;
                lr_w_1[0 + 2] = _uv4_4.z;
                lr_w_1[0 + 3] = _uv4_4.w;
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
                    : "=l"(*reinterpret_cast<unsigned long long*>(&h2[_pair * 2]))
                    : "r"(lr_w_1[_pair]));
            }
        }
        #pragma unroll 1
        for (int t = t0; t < t1; t++) {
            alignas(8) float xv[8];
            alignas(8) unsigned int lr_w_2[4];
            {
                uint4 _uv4_5 = *reinterpret_cast<const uint4*>(qkv + t * qkv_row_words + cg * 4);
                lr_w_2[0 + 0] = _uv4_5.x;
                lr_w_2[0 + 1] = _uv4_5.y;
                lr_w_2[0 + 2] = _uv4_5.z;
                lr_w_2[0 + 3] = _uv4_5.w;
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
                    : "=l"(*reinterpret_cast<unsigned long long*>(&xv[_pair * 2]))
                    : "r"(lr_w_2[_pair]));
            }
            alignas(8) float uv[8];
            alignas(8) unsigned int cw[4];
            #pragma unroll
            for (int ch_1 = 0; ch_1 < 8; ch_1++) {
                uv[ch_1] = __fmaf_rn(wv[ch_1 * 4 + 3], xv[ch_1], __fmaf_rn(wv[ch_1 * 4 + 2], h2[ch_1], __fmaf_rn(wv[ch_1 * 4 + 1], h1[ch_1], __fmaf_rn(wv[ch_1 * 4], h0[ch_1], 0.0f))));
            }
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                cw[_lp] = *(uint32_t*)&_h2;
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
                    : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                    : "r"(cw[_pair]));
            }
            #pragma unroll
            for (int ch_2 = 0; ch_2 < 8; ch_2++) {
                float _neg_7;
                asm("neg.f32 %0, %1;" : "=f"(_neg_7) : "f"(uv[ch_2]));
                float _exp_6 = expf(_neg_7);
                float den;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den) : "f"(_exp_6), "f"(1.0f));
                float _fdiv_8 = __fdiv_rn(1.0f, den);
                uv[ch_2] = mul_f32_rn_noftz(uv[ch_2], _fdiv_8);
            }
            #pragma unroll
            for (int _lp = 0; _lp < 4; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                cw[_lp] = *(uint32_t*)&_h2;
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
                    : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                    : "r"(cw[_pair]));
            }
            alignas(8) unsigned int ow[4];
            if (cg < 512) {
                float ss = 0.0f;
                #pragma unroll
                for (int ch_3 = 0; ch_3 < 8; ch_3++) {
                    ss = __fmaf_rn(uv[ch_3], uv[ch_3], ss);
                }
                #pragma unroll
                for (int step = 0; step < 4; step++) {
                    float _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, ss, 8 >> step);
                    ss += _shfl_xor_sync_9;
                }
                float _sqrt_10;
                asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(_sqrt_10) : "f"(ss + 1e-06f));
                float inv = __fdiv_rn(1.0f, _sqrt_10);
                #pragma unroll
                for (int ch_4 = 0; ch_4 < 8; ch_4++) {
                    uv[ch_4] = mul_f32_rn_noftz(uv[ch_4], inv);
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    ow[_lp] = *(uint32_t*)&_h2;
                }
                if (cg < 256) {
                    reinterpret_cast<int4*>(q_out + (t * 1024 + cg * 4))[0] = reinterpret_cast<int4*>(ow)[0];
                } else {
                    reinterpret_cast<int4*>(k_out + (t * 1024 + (cg - 256) * 4))[0] = reinterpret_cast<int4*>(ow)[0];
                }
            } else {
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    ow[_lp] = *(uint32_t*)&_h2;
                }
                reinterpret_cast<int4*>(v_out + (t * 3072 + (cg - 512) * 4))[0] = reinterpret_cast<int4*>(ow)[0];
            }
            #pragma unroll
            for (int ch_5 = 0; ch_5 < 8; ch_5++) {
                h0[ch_5] = h1[ch_5];
                h1[ch_5] = h2[ch_5];
                h2[ch_5] = xv[ch_5];
            }
        }
        if (tile == 0) {
            alignas(8) unsigned int cols[16];
            uint32_t _prmt_11;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_11) : "r"(sw[0]), "r"(sw[2]));
            cols[0] = _prmt_11;
            uint32_t _prmt_12;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_12) : "r"(sw[4]), "r"(sw[6]));
            cols[1] = _prmt_12;
            uint32_t _prmt_13;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_13) : "r"(sw[8]), "r"(sw[10]));
            cols[2] = _prmt_13;
            uint32_t _prmt_14;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_14) : "r"(sw[12]), "r"(sw[14]));
            cols[3] = _prmt_14;
            uint32_t _prmt_15;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_15) : "r"(sw[0]), "r"(sw[2]));
            cols[4] = _prmt_15;
            uint32_t _prmt_16;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_16) : "r"(sw[4]), "r"(sw[6]));
            cols[5] = _prmt_16;
            uint32_t _prmt_17;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_17) : "r"(sw[8]), "r"(sw[10]));
            cols[6] = _prmt_17;
            uint32_t _prmt_18;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_18) : "r"(sw[12]), "r"(sw[14]));
            cols[7] = _prmt_18;
            uint32_t _prmt_19;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_19) : "r"(sw[1]), "r"(sw[3]));
            cols[8] = _prmt_19;
            uint32_t _prmt_20;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_20) : "r"(sw[5]), "r"(sw[7]));
            cols[9] = _prmt_20;
            uint32_t _prmt_21;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_21) : "r"(sw[9]), "r"(sw[11]));
            cols[10] = _prmt_21;
            uint32_t _prmt_22;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_22) : "r"(sw[13]), "r"(sw[15]));
            cols[11] = _prmt_22;
            uint32_t _prmt_23;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_23) : "r"(sw[1]), "r"(sw[3]));
            cols[12] = _prmt_23;
            uint32_t _prmt_24;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_24) : "r"(sw[5]), "r"(sw[7]));
            cols[13] = _prmt_24;
            uint32_t _prmt_25;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_25) : "r"(sw[9]), "r"(sw[11]));
            cols[14] = _prmt_25;
            uint32_t _prmt_26;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_26) : "r"(sw[13]), "r"(sw[15]));
            cols[15] = _prmt_26;
            alignas(8) unsigned int src[16];
            alignas(8) unsigned int rw[4];
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(rw[0 + 0]), "+r"(rw[0 + 1]), "+r"(rw[0 + 2]), "+r"(rw[0 + 3]) : "l"(qkv + (rows + -4) * qkv_row_words + cg * 4), "r"((int)(rows >= 4)) : "memory");
            src[0] = ((rows >= 4) ? rw[0] : ((rows == 1) ? cols[4] : ((rows == 2) ? cols[8] : cols[12])));
            src[1] = ((rows >= 4) ? rw[1] : ((rows == 1) ? cols[5] : ((rows == 2) ? cols[9] : cols[13])));
            src[2] = ((rows >= 4) ? rw[2] : ((rows == 1) ? cols[6] : ((rows == 2) ? cols[10] : cols[14])));
            src[3] = ((rows >= 4) ? rw[3] : ((rows == 1) ? cols[7] : ((rows == 2) ? cols[11] : cols[15])));
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(rw[0 + 0]), "+r"(rw[0 + 1]), "+r"(rw[0 + 2]), "+r"(rw[0 + 3]) : "l"(qkv + (rows + -3) * qkv_row_words + cg * 4), "r"((int)(rows + 1 >= 4)) : "memory");
            src[4] = ((rows + 1 >= 4) ? rw[0] : ((rows + 1 == 1) ? cols[4] : ((rows + 1 == 2) ? cols[8] : cols[12])));
            src[5] = ((rows + 1 >= 4) ? rw[1] : ((rows + 1 == 1) ? cols[5] : ((rows + 1 == 2) ? cols[9] : cols[13])));
            src[6] = ((rows + 1 >= 4) ? rw[2] : ((rows + 1 == 1) ? cols[6] : ((rows + 1 == 2) ? cols[10] : cols[14])));
            src[7] = ((rows + 1 >= 4) ? rw[3] : ((rows + 1 == 1) ? cols[7] : ((rows + 1 == 2) ? cols[11] : cols[15])));
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(rw[0 + 0]), "+r"(rw[0 + 1]), "+r"(rw[0 + 2]), "+r"(rw[0 + 3]) : "l"(qkv + (rows + -2) * qkv_row_words + cg * 4), "r"((int)(rows + 2 >= 4)) : "memory");
            src[8] = ((rows + 2 >= 4) ? rw[0] : ((rows + 2 == 1) ? cols[4] : ((rows + 2 == 2) ? cols[8] : cols[12])));
            src[9] = ((rows + 2 >= 4) ? rw[1] : ((rows + 2 == 1) ? cols[5] : ((rows + 2 == 2) ? cols[9] : cols[13])));
            src[10] = ((rows + 2 >= 4) ? rw[2] : ((rows + 2 == 1) ? cols[6] : ((rows + 2 == 2) ? cols[10] : cols[14])));
            src[11] = ((rows + 2 >= 4) ? rw[3] : ((rows + 2 == 1) ? cols[7] : ((rows + 2 == 2) ? cols[11] : cols[15])));
            asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %5, 0;\n\t@p ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n\t}" : "+r"(rw[0 + 0]), "+r"(rw[0 + 1]), "+r"(rw[0 + 2]), "+r"(rw[0 + 3]) : "l"(qkv + (rows + -1) * qkv_row_words + cg * 4), "r"((int)(rows + 3 >= 4)) : "memory");
            src[12] = ((rows + 3 >= 4) ? rw[0] : ((rows + 3 == 1) ? cols[4] : ((rows + 3 == 2) ? cols[8] : cols[12])));
            src[13] = ((rows + 3 >= 4) ? rw[1] : ((rows + 3 == 1) ? cols[5] : ((rows + 3 == 2) ? cols[9] : cols[13])));
            src[14] = ((rows + 3 >= 4) ? rw[2] : ((rows + 3 == 1) ? cols[6] : ((rows + 3 == 2) ? cols[10] : cols[14])));
            src[15] = ((rows + 3 >= 4) ? rw[3] : ((rows + 3 == 1) ? cols[7] : ((rows + 3 == 2) ? cols[11] : cols[15])));
            alignas(8) unsigned int out[16];
            uint32_t _prmt_27;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_27) : "r"(src[0]), "r"(src[4]));
            out[0] = _prmt_27;
            uint32_t _prmt_28;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_28) : "r"(src[8]), "r"(src[12]));
            out[1] = _prmt_28;
            uint32_t _prmt_29;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_29) : "r"(src[0]), "r"(src[4]));
            out[2] = _prmt_29;
            uint32_t _prmt_30;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_30) : "r"(src[8]), "r"(src[12]));
            out[3] = _prmt_30;
            uint32_t _prmt_31;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_31) : "r"(src[1]), "r"(src[5]));
            out[4] = _prmt_31;
            uint32_t _prmt_32;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_32) : "r"(src[9]), "r"(src[13]));
            out[5] = _prmt_32;
            uint32_t _prmt_33;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_33) : "r"(src[1]), "r"(src[5]));
            out[6] = _prmt_33;
            uint32_t _prmt_34;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_34) : "r"(src[9]), "r"(src[13]));
            out[7] = _prmt_34;
            uint32_t _prmt_35;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_35) : "r"(src[2]), "r"(src[6]));
            out[8] = _prmt_35;
            uint32_t _prmt_36;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_36) : "r"(src[10]), "r"(src[14]));
            out[9] = _prmt_36;
            uint32_t _prmt_37;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_37) : "r"(src[2]), "r"(src[6]));
            out[10] = _prmt_37;
            uint32_t _prmt_38;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_38) : "r"(src[10]), "r"(src[14]));
            out[11] = _prmt_38;
            uint32_t _prmt_39;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_39) : "r"(src[3]), "r"(src[7]));
            out[12] = _prmt_39;
            uint32_t _prmt_40;
            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_40) : "r"(src[11]), "r"(src[15]));
            out[13] = _prmt_40;
            uint32_t _prmt_41;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_41) : "r"(src[3]), "r"(src[7]));
            out[14] = _prmt_41;
            uint32_t _prmt_42;
            asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(_prmt_42) : "r"(src[11]), "r"(src[15]));
            out[15] = _prmt_42;
            #pragma unroll
            for (int h_2 = 0; h_2 < 4; h_2++) {
                reinterpret_cast<int4*>(conv_state + (cg * 16 + h_2 * 4))[0] = reinterpret_cast<int4*>(out + (h_2 * 4))[0];
            }
        }
    }
}

} // extern "C"
