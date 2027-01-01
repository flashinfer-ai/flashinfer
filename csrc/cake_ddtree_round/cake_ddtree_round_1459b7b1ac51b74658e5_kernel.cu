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

__device__ __forceinline__ uint32_t elect_sync() {
    uint32_t pred = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %%px;\n\t"
        "elect.sync _|%%px, %1;\n\t"
        "@%%px mov.s32 %0, 1;\n\t"
        "}\n"
        : "+r"(pred)
        : "r"(0xFFFFFFFF));
    return pred;
}


__device__ __forceinline__ void mbarrier_init(int mbar_addr, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
        :: "r"(mbar_addr), "r"(count) : "memory");
}



__device__ __forceinline__ void mbarrier_wait_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        ".reg .u32 WAIT_ADDR;\n\t"
        "mov.u32 WAIT_ADDR, %0;\n\t"
        "LAB_WAIT_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [WAIT_ADDR], %1, %2;\n\t"
        "@P1 bra.uni DONE_HINT;\n\t"
        "bra.uni LAB_WAIT_HINT;\n\t"
        "DONE_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive(int mbar_addr) {
    asm volatile(
        "mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
        :: "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
}





extern "C" {

__global__ __launch_bounds__(160, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_1459b7b1ac51b74658e5(const __grid_constant__ CUtensorMap W, const __grid_constant__ CUtensorMap SW, const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap SX, int* __restrict__ node_argmax, float* __restrict__ node_margin, unsigned long long* __restrict__ keys, unsigned int* __restrict__ ticket, float* __restrict__ pairs, int* __restrict__ valid_count, float g_x, float g_w)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(keys));
    __builtin_assume(__isGlobal(keys));

    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 24)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* W_stage = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int W_addr = smem + 1024;
    uint8_t* X_stage = reinterpret_cast<uint8_t*>(smem_raw + 50176);
    const int X_addr = smem + 50176;
    uint8_t* SW_stage = reinterpret_cast<uint8_t*>(smem_raw + 62464);
    const int SW_addr = smem + 62464;
    uint8_t* SX_stage = reinterpret_cast<uint8_t*>(smem_raw + 68608);
    const int SX_addr = smem + 68608;
    float* red_best = reinterpret_cast<float*>(smem_raw + 70144);
    const int red_best_addr = smem + 70144;
    int* red_arg = reinterpret_cast<int*>(smem_raw + 70656);
    const int red_arg_addr = smem + 70656;
    float* red_second = reinterpret_cast<float*>(smem_raw + 71168);
    const int red_second_addr = smem + 71168;
    int* last = reinterpret_cast<int*>(smem_raw + 71680);
    const int last_addr = smem + 71680;

    // Mbarrier init (6 barriers at smem_raw[0..48))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 3 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            // empty: 3 barriers, init_count=4
            mbarrier_init(smem + 24, 4);
            mbarrier_init(smem + 32, 4);
            mbarrier_init(smem + 40, 4);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();

    // ---- Role: producer ----
    if (warp == 0) {
        { // producer_main
            unsigned int load_stage = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int load_tile = bid; load_tile < 1940; load_tile += num_bids) {
                if (elect_sync()) {
                    #pragma unroll 1
                    for (int kt = 0; kt < 20; kt++) {
                        mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                        mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 23040);
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(W_addr + load_stage * 16384), "l"((&W)), "r"(kt * 128), "r"(load_tile * 128),
                               "r"(full_addr + (load_stage) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SW_addr + load_stage * 2048), "l"((&SW)), "r"(kt * 16), "r"(load_tile * 128),
                               "r"(full_addr + (load_stage) * 8), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + load_stage * 4096), "l"((&X)), "r"(kt * 128), "r"(0),
                               "r"(full_addr + (load_stage) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(SX_addr + load_stage * 512), "l"((&SX)), "r"(kt * 16), "r"(0),
                               "r"(full_addr + (load_stage) * 8), "l"(0x14F0000000000000ULL) : "memory");
                        load_stage += 1;
                        if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                    }
                }
            }
        }
    }
    // ---- Role: mma ----
    if (warp >= 1 && warp <= 4) {
        { // mma_main
            unsigned int mma_stage = 0;
            int warp_id_in_role = warp - 1;
            int warp_1 = warp_id_in_role;
            int role_tid = warp_1 * 32 + lane;
            int m_valid = valid_count[0];
            if (m_valid > 32) {
                m_valid = 32;
            }
            float G = g_x * g_w;
            unsigned long long shift32 = 32;
            unsigned long long mask64 = 4294967295ll;
            alignas(8) float accum[32];
            alignas(8) unsigned int a_frag[8];
            alignas(8) unsigned int b_frag[8];
            alignas(8) unsigned int sfa[2];
            alignas(8) unsigned int sfb[4];
            alignas(8) float best[8];
            alignas(8) int arg[8];
            alignas(8) float second[8];
            alignas(8) float pair[2];
            #pragma unroll
            for (int s = 0; s < 8; s++) {
                best[s] = -CUDART_INF_F;
                arg[s] = 248320;
                second[s] = -CUDART_INF_F;
            }
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int tile = bid; tile < 1940; tile += num_bids) {
                #pragma unroll
                for (int r = 0; r < 32; r++) {
                    accum[r] = 0.0f;
                }
                #pragma unroll 1
                for (int kt_1 = 0; kt_1 < 20; kt_1++) {
                    mbarrier_wait_hint(full_addr + (mma_stage) * 8, _phase_full, 10000000);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ks++) {
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                            : "r"(W_addr + mma_stage * 16384 + (unsigned int)((warp_1 * 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (warp_1 * 32 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_0 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_0 = ((_mma_sf_lane_0 >> 2) + ((_mma_sf_lane_0 & 1u) << 3));
                            uint32_t _mma_sf_addr_0 = (uint32_t)(SW_addr + mma_stage * 2048 + (unsigned int)(warp_1 * 32 * 16 + ks * 4)) + _mma_sf_row_0 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[0]) : "r"(_mma_sf_addr_0) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[4]), "=r"(a_frag[5]), "=r"(a_frag[6]), "=r"(a_frag[7])
                            : "r"(W_addr + mma_stage * 16384 + (unsigned int)((warp_1 * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 4) * 16 ^ (warp_1 * 32 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) & 7) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_1 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_1 = ((_mma_sf_lane_1 >> 2) + ((_mma_sf_lane_1 & 1u) << 3));
                            uint32_t _mma_sf_addr_1 = (uint32_t)(SW_addr + mma_stage * 2048 + (unsigned int)((warp_1 * 32 + 16) * 16 + ks * 4)) + _mma_sf_row_1 * (uint32_t)16;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[1]) : "r"(_mma_sf_addr_1) : "memory");
                        }
                        if (m_valid > 0) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                                : "r"(X_addr + mma_stage * 4096 + (unsigned int)(((lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ ((lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
                                uint32_t _mma_sf_lane_2 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_2 = (_mma_sf_lane_2 >> 2);
                                uint32_t _mma_sf_addr_2 = (uint32_t)(SX_addr + mma_stage * 512 + (unsigned int)(ks * 4)) + _mma_sf_row_2 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[0]) : "r"(_mma_sf_addr_2) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                                : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[16]), "+f"(accum[(16) + 1]), "+f"(accum[(16) + 2]), "+f"(accum[(16) + 3])
                                : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
                                uint32_t _mma_sf_lane_3 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_3 = (_mma_sf_lane_3 >> 2);
                                uint32_t _mma_sf_addr_3 = (uint32_t)(SX_addr + mma_stage * 512 + (unsigned int)(128 + ks * 4)) + _mma_sf_row_3 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[1]) : "r"(_mma_sf_addr_3) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                                : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[20]), "+f"(accum[(20) + 1]), "+f"(accum[(20) + 2]), "+f"(accum[(20) + 3])
                                : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                        if (m_valid > 16) {
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                                : "r"(X_addr + mma_stage * 4096 + (unsigned int)((16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 128) + (unsigned int)(ks * 32 + (lane >> 3 & 1) * 16 ^ (16 + (lane >> 4 & 1) * 8 + (lane & 7) & 7) << 4))
                                : "memory");
                            {
                                uint32_t _mma_sf_lane_4 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_4 = (_mma_sf_lane_4 >> 2);
                                uint32_t _mma_sf_addr_4 = (uint32_t)(SX_addr + mma_stage * 512 + (unsigned int)(256 + ks * 4)) + _mma_sf_row_4 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[2]) : "r"(_mma_sf_addr_4) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                                : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[24]), "+f"(accum[(24) + 1]), "+f"(accum[(24) + 2]), "+f"(accum[(24) + 3])
                                : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                            {
                                uint32_t _mma_sf_lane_5 = ((uint32_t)threadIdx.x) & 31u;
                                uint32_t _mma_sf_row_5 = (_mma_sf_lane_5 >> 2);
                                uint32_t _mma_sf_addr_5 = (uint32_t)(SX_addr + mma_stage * 512 + (unsigned int)(384 + ks * 4)) + _mma_sf_row_5 * (uint32_t)16;
                                asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[3]) : "r"(_mma_sf_addr_5) : "memory");
                            }
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[12]), "+f"(accum[(12) + 1]), "+f"(accum[(12) + 2]), "+f"(accum[(12) + 3])
                                : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                                : "+f"(accum[28]), "+f"(accum[(28) + 1]), "+f"(accum[(28) + 2]), "+f"(accum[(28) + 3])
                                : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(empty_addr + (mma_stage) * 8);
                    }
                    mma_stage += 1;
                    if (mma_stage == 3) { mma_stage = 0; _phase_full ^= 1; }
                }
                #pragma unroll
                for (int mm = 0; mm < 2; mm++) {
                    #pragma unroll
                    for (int jh = 0; jh < 2; jh++) {
                        #pragma unroll
                        for (int n8 = 0; n8 < 4; n8++) {
                            #pragma unroll
                            for (int jj = 0; jj < 2; jj++) {
                                float logit = accum[(mm * 4 + n8) * 4 + jh * 2 + jj] * G;
                                arg[n8 * 2 + jj] = ((logit > best[n8 * 2 + jj]) ? tile * 128 + warp_1 * 32 + mm * 16 + (lane >> 2) + jh * 8 : arg[n8 * 2 + jj]);
                                best[n8 * 2 + jj] = ((logit > best[n8 * 2 + jj]) ? logit : best[n8 * 2 + jj]);
                            }
                        }
                    }
                }
            }
            float peer = 0.0f;
            int peer_arg = 0;
            float peer_second = 0.0f;
            #pragma unroll
            for (int s_1 = 0; s_1 < 8; s_1++) {
                float lane_best = best[s_1];
                int lane_arg = arg[s_1];
                float lane_second = second[s_1];
                float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 4);
                peer = _shfl_xor_sync_6;
                int _shfl_xor_sync_7 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 4);
                peer_arg = _shfl_xor_sync_7;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 8);
                peer = _shfl_xor_sync_8;
                int _shfl_xor_sync_9 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 8);
                peer_arg = _shfl_xor_sync_9;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, lane_best, 16);
                peer = _shfl_xor_sync_10;
                int _shfl_xor_sync_11 = __shfl_xor_sync(0xFFFFFFFF, lane_arg, 16);
                peer_arg = _shfl_xor_sync_11;
                if (peer == lane_best) {
                    if (peer_arg < lane_arg) {
                        lane_arg = peer_arg;
                    }
                }
                if (peer > lane_best) {
                    lane_best = peer;
                    lane_arg = peer_arg;
                }
                best[s_1] = lane_best;
                arg[s_1] = lane_arg;
                second[s_1] = lane_second;
            }
            if (lane < 4) {
                #pragma unroll
                for (int s_2 = 0; s_2 < 8; s_2++) {
                    red_best[warp_1 * 32 + (s_2 >> 1) * 8 + lane * 2 + (s_2 & 1)] = best[s_2];
                    red_arg[warp_1 * 32 + (s_2 >> 1) * 8 + lane * 2 + (s_2 & 1)] = arg[s_2];
                }
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (role_tid < 32) {
                float row_best = red_best[role_tid];
                int row_arg = red_arg[role_tid];
                float row_second = -CUDART_INF_F;
                #pragma unroll
                for (int w = 1; w < 4; w++) {
                    float other = red_best[w * 32 + role_tid];
                    int other_arg = red_arg[w * 32 + role_tid];
                    if (other == row_best) {
                        if (other_arg < row_arg) {
                            row_arg = other_arg;
                        }
                    }
                    if (other > row_best) {
                        row_best = other;
                        row_arg = other_arg;
                    }
                }
                if (role_tid < m_valid) {
                    uint32_t _amf_u_12 = __float_as_uint(row_best);
                    uint32_t _amf_mask_12 = -int32_t(_amf_u_12 >> 31) | 0x80000000u;
                    unsigned int code = _amf_u_12 ^ _amf_mask_12;
                    if (code == 2147483647) {
                        code = 2147483648u;
                    }
                    unsigned long long key = (unsigned long long)code << shift32 | mask64 - (unsigned long long)row_arg;
                    atomicMax(&keys[role_tid], key);
                }
            }
            __threadfence();
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (role_tid == 0) {
                int is_last = 0;
                uint32_t arrival;
                asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                    : "=r"(arrival) : "l"(ticket), "r"(static_cast<uint32_t>((unsigned int)(num_bids - 1))) : "memory");
                if (arrival == (unsigned int)(num_bids - 1)) {
                    is_last = 1;
                }
                last[0] = is_last;
            }
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (last[0] != 0) {
                __threadfence();
                if (role_tid < 32) {
                    unsigned long long _atom_bits_13;
                    asm volatile("atom.relaxed.gpu.global.exch.b64 %0, [%1], %2;" : "=l"(_atom_bits_13) : "l"(&keys[role_tid]), "l"(static_cast<unsigned long long>(0ull)) : "memory");
                    unsigned long long old = _atom_bits_13;
                    if (role_tid < m_valid) {
                        *(reinterpret_cast<int*>(node_argmax) + (role_tid)) = (int)(mask64 - (old & mask64));
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
