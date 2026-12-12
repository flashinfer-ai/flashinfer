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

__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256) void
kernel_cake_ddtree_round_d0959ecc42df0fddc5bd(unsigned int* __restrict__ embedding, int* __restrict__ token, unsigned int* __restrict__ w_eff, float* __restrict__ g_x, unsigned int* __restrict__ x_out, unsigned int* __restrict__ y_out, unsigned int* __restrict__ packed, uint8_t* __restrict__ sf, int M, int vocab)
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
    float* partials = reinterpret_cast<float*>(smem_raw + 0);
    const int partials_addr = smem + 0;

    // === Task calls (declaration order) ===
    alignas(8) float wv[16];
    alignas(8) float wv_hi[16];
    alignas(8) unsigned int ww[8];
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        {
            uint4 _uv4_0 = *reinterpret_cast<const uint4*>(w_eff + (tid * 8 + h * 4) + 0);
            ww[h * 4 + 0] = _uv4_0.x;
            ww[h * 4 + 1] = _uv4_0.y;
            ww[h * 4 + 2] = _uv4_0.z;
            ww[h * 4 + 3] = _uv4_0.w;
        }
    }
    #pragma unroll
    for (int _pair = 0; _pair < 8; _pair++) {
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
    if (tid < 64) {
        #pragma unroll
        for (int h_1 = 0; h_1 < 2; h_1++) {
            {
                uint4 _uv4_1 = *reinterpret_cast<const uint4*>(w_eff + ((tid + 256) * 8 + h_1 * 4) + 0);
                ww[h_1 * 4 + 0] = _uv4_1.x;
                ww[h_1 * 4 + 1] = _uv4_1.y;
                ww[h_1 * 4 + 2] = _uv4_1.z;
                ww[h_1 * 4 + 3] = _uv4_1.w;
            }
        }
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
            asm volatile(
                "{\n\t"
                ".reg .b16 h_lo, h_hi;\n\t"
                ".reg .b32 f_lo, f_hi;\n\t"
                "mov.b32 {h_lo, h_hi}, %1;\n\t"
                "cvt.f32.f16 f_lo, h_lo;\n\t"
                "cvt.f32.f16 f_hi, h_hi;\n\t"
                "mov.b64 %0, {f_lo, f_hi};\n\t"
                "}\n"
                : "=l"(*reinterpret_cast<unsigned long long*>(&wv_hi[_pair * 2]))
                : "r"(ww[_pair]));
        }
    }
    #pragma unroll 1
    for (int row = bid; row < M; row += num_bids) {
        int col = tid * 8;
        int at = row * 2560 + col;
        int src_at = token[row] * 2560 + col;
        alignas(8) float xv[16];
        alignas(8) unsigned int hw[8];
        alignas(8) float xv_hi[16];
        alignas(8) unsigned int hw_hi[8];
        #pragma unroll
        for (int h_2 = 0; h_2 < 2; h_2++) {
            {
                uint4 _uv4_2 = *reinterpret_cast<const uint4*>(embedding + (src_at + h_2 * 4) + 0);
                hw[h_2 * 4 + 0] = _uv4_2.x;
                hw[h_2 * 4 + 1] = _uv4_2.y;
                hw[h_2 * 4 + 2] = _uv4_2.z;
                hw[h_2 * 4 + 3] = _uv4_2.w;
            }
        }
        #pragma unroll
        for (int _pair = 0; _pair < 8; _pair++) {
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
                : "r"(hw[_pair]));
        }
        #pragma unroll
        for (int h_3 = 0; h_3 < 2; h_3++) {
            reinterpret_cast<int4*>(x_out + (at + h_3 * 4))[0] = reinterpret_cast<int4*>(hw + (h_3 * 4))[0];
        }
        if (tid < 64) {
            #pragma unroll
            for (int h_4 = 0; h_4 < 2; h_4++) {
                {
                    uint4 _uv4_3 = *reinterpret_cast<const uint4*>(embedding + (src_at + 2048 + h_4 * 4) + 0);
                    hw_hi[h_4 * 4 + 0] = _uv4_3.x;
                    hw_hi[h_4 * 4 + 1] = _uv4_3.y;
                    hw_hi[h_4 * 4 + 2] = _uv4_3.z;
                    hw_hi[h_4 * 4 + 3] = _uv4_3.w;
                }
            }
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&xv_hi[_pair * 2]))
                    : "r"(hw_hi[_pair]));
            }
            #pragma unroll
            for (int h_5 = 0; h_5 < 2; h_5++) {
                reinterpret_cast<int4*>(x_out + (at + 2048 + h_5 * 4))[0] = reinterpret_cast<int4*>(hw_hi + (h_5 * 4))[0];
            }
        }
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            total = __fmaf_rn(xv[i], xv[i], total);
        }
        if (tid < 64) {
            #pragma unroll
            for (int i_1 = 0; i_1 < 16; i_1++) {
                total = __fmaf_rn(xv_hi[i_1], xv_hi[i_1], total);
            }
        }
        #pragma unroll
        for (int step = 0; step < 5; step++) {
            float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, total, 16 >> step);
            total += _shfl_xor_sync_4;
        }
        if (lane == 0) {
            partials[warp] = total;
        }
        __syncthreads();
        float row_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            row_sum += partials[w];
        }
        float _fdiv_5 = __fdiv_rn(row_sum, 5120.0f);
        float rms;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(rms) : "f"(_fdiv_5 + 1e-06f));
        #pragma unroll
        for (int i_2 = 0; i_2 < 16; i_2++) {
            float _fdiv_6 = __fdiv_rn(xv[i_2], rms);
            xv[i_2] = mul_f32_rn_noftz(_fdiv_6, wv[i_2]);
        }
        #pragma unroll
        for (int _lp = 0; _lp < 8; _lp++) {
            __half2 _h2 = __float22half2_rn(make_float2(xv[_lp*2 + 0], xv[_lp*2+1 + 0]));
            hw[_lp] = *(uint32_t*)&_h2;
        }
        #pragma unroll
        for (int h_6 = 0; h_6 < 2; h_6++) {
            reinterpret_cast<int4*>(y_out + (at + h_6 * 4))[0] = reinterpret_cast<int4*>(hw + (h_6 * 4))[0];
        }
        #pragma unroll
        for (int v = 0; v < 1; v++) {
            alignas(8) float qv[16];
            #pragma unroll
            for (int _pair = 0; _pair < 8; _pair++) {
                asm volatile(
                    "{\n\t"
                    ".reg .b16 h_lo, h_hi;\n\t"
                    ".reg .b32 f_lo, f_hi;\n\t"
                    "mov.b32 {h_lo, h_hi}, %1;\n\t"
                    "cvt.f32.f16 f_lo, h_lo;\n\t"
                    "cvt.f32.f16 f_hi, h_hi;\n\t"
                    "mov.b64 %0, {f_lo, f_hi};\n\t"
                    "}\n"
                    : "=l"(*reinterpret_cast<unsigned long long*>(&qv[_pair * 2]))
                    : "r"(hw[_pair]));
            }
            float g = g_x[v];
            float q_amax = 0.0f;
            #pragma unroll
            for (int i_3 = 0; i_3 < 16; i_3++) {
                float _abs_7;
                asm("abs.f32 %0, %1;" : "=f"(_abs_7) : "f"(qv[i_3]));
                q_amax = max_noftz(q_amax, _abs_7);
            }
            float q_v = __fdiv_rn(q_amax, mul_f32_rn_noftz(g, 6.0f));
            uint16_t q_sf_pair;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair) : "f"(0.0f), "f"(q_v));
            unsigned int q_sf_byte = (unsigned int)q_sf_pair & 255;
            uint16_t _e4m3x2_decode_9 = (uint16_t)(q_sf_byte & 0xFFu);
            uint32_t _f16x2_decode_9;
            float _fp8_e4m3_decode_8;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_9) : "h"(_e4m3x2_decode_9));
            uint16_t _f16_decode_9 = (uint16_t)_f16x2_decode_9;
            asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_8) : "h"(_f16_decode_9));
            float q_scale;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale) : "f"(_fp8_e4m3_decode_8), "f"(g));
            float _fdiv_10 = __fdiv_rn(1.0f, q_scale);
            float q_rcp = ((q_sf_byte != 0) ? _fdiv_10 : 0.0f);
            #pragma unroll
            for (int i_4 = 0; i_4 < 16; i_4++) {
                qv[i_4] = mul_f32_rn_noftz(qv[i_4], q_rcp);
            }
            alignas(8) unsigned int q_codes[2];
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
            asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes[1]) : "f"(qv[8]), "f"(qv[9]), "f"(qv[10]), "f"(qv[11]), "f"(qv[12]), "f"(qv[13]), "f"(qv[14]), "f"(qv[15]));
            reinterpret_cast<int2*>(packed + 0 + (row * 320 + tid) * 2)[0] = reinterpret_cast<int2*>(q_codes)[0];
            *(reinterpret_cast<unsigned char*>(sf + 0 + (row * 320 + tid)) + (0)) = (unsigned char)(q_sf_byte);
        }
        if (tid < 64) {
            #pragma unroll
            for (int i_5 = 0; i_5 < 16; i_5++) {
                float _fdiv_11 = __fdiv_rn(xv_hi[i_5], rms);
                xv_hi[i_5] = mul_f32_rn_noftz(_fdiv_11, wv_hi[i_5]);
            }
            #pragma unroll
            for (int _lp = 0; _lp < 8; _lp++) {
                __half2 _h2 = __float22half2_rn(make_float2(xv_hi[_lp*2 + 0], xv_hi[_lp*2+1 + 0]));
                hw_hi[_lp] = *(uint32_t*)&_h2;
            }
            #pragma unroll
            for (int h_7 = 0; h_7 < 2; h_7++) {
                reinterpret_cast<int4*>(y_out + (at + 2048 + h_7 * 4))[0] = reinterpret_cast<int4*>(hw_hi + (h_7 * 4))[0];
            }
            #pragma unroll
            for (int v_1 = 0; v_1 < 1; v_1++) {
                alignas(8) float qv_1[16];
                #pragma unroll
                for (int _pair = 0; _pair < 8; _pair++) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b16 h_lo, h_hi;\n\t"
                        ".reg .b32 f_lo, f_hi;\n\t"
                        "mov.b32 {h_lo, h_hi}, %1;\n\t"
                        "cvt.f32.f16 f_lo, h_lo;\n\t"
                        "cvt.f32.f16 f_hi, h_hi;\n\t"
                        "mov.b64 %0, {f_lo, f_hi};\n\t"
                        "}\n"
                        : "=l"(*reinterpret_cast<unsigned long long*>(&qv_1[_pair * 2]))
                        : "r"(hw_hi[_pair]));
                }
                float g_1 = g_x[v_1];
                float q_amax_1 = 0.0f;
                #pragma unroll
                for (int i_6 = 0; i_6 < 16; i_6++) {
                    float _abs_12;
                    asm("abs.f32 %0, %1;" : "=f"(_abs_12) : "f"(qv_1[i_6]));
                    q_amax_1 = max_noftz(q_amax_1, _abs_12);
                }
                float q_v_1 = __fdiv_rn(q_amax_1, mul_f32_rn_noftz(g_1, 6.0f));
                uint16_t q_sf_pair_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_1) : "f"(0.0f), "f"(q_v_1));
                unsigned int q_sf_byte_1 = (unsigned int)q_sf_pair_1 & 255;
                uint16_t _e4m3x2_decode_14 = (uint16_t)(q_sf_byte_1 & 0xFFu);
                uint32_t _f16x2_decode_14;
                float _fp8_e4m3_decode_13;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_14) : "h"(_e4m3x2_decode_14));
                uint16_t _f16_decode_14 = (uint16_t)_f16x2_decode_14;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_13) : "h"(_f16_decode_14));
                float q_scale_1;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1) : "f"(_fp8_e4m3_decode_13), "f"(g_1));
                float _fdiv_15 = __fdiv_rn(1.0f, q_scale_1);
                float q_rcp_1 = ((q_sf_byte_1 != 0) ? _fdiv_15 : 0.0f);
                #pragma unroll
                for (int i_7 = 0; i_7 < 16; i_7++) {
                    qv_1[i_7] = mul_f32_rn_noftz(qv_1[i_7], q_rcp_1);
                }
                alignas(8) unsigned int q_codes_1[2];
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1[0]) : "f"(qv_1[0]), "f"(qv_1[1]), "f"(qv_1[2]), "f"(qv_1[3]), "f"(qv_1[4]), "f"(qv_1[5]), "f"(qv_1[6]), "f"(qv_1[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(q_codes_1[1]) : "f"(qv_1[8]), "f"(qv_1[9]), "f"(qv_1[10]), "f"(qv_1[11]), "f"(qv_1[12]), "f"(qv_1[13]), "f"(qv_1[14]), "f"(qv_1[15]));
                reinterpret_cast<int2*>(packed + 0 + (row * 320 + (tid + 256)) * 2)[0] = reinterpret_cast<int2*>(q_codes_1)[0];
                *(reinterpret_cast<unsigned char*>(sf + 0 + (row * 320 + (tid + 256))) + (0)) = (unsigned char)(q_sf_byte_1);
            }
        }
        __syncthreads();
    }
}

} // extern "C"
