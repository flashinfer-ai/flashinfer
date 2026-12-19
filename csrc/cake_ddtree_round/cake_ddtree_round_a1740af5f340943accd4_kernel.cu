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





__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}

extern "C" {

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_a1740af5f340943accd4(const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap SX, const __grid_constant__ CUtensorMap W0, const __grid_constant__ CUtensorMap SW0, const __grid_constant__ CUtensorMap W1, const __grid_constant__ CUtensorMap SW1, const __grid_constant__ CUtensorMap W2, const __grid_constant__ CUtensorMap SW2, unsigned int* __restrict__ y0, unsigned int* __restrict__ y1, unsigned int* __restrict__ y2, float* __restrict__ layer_gx, float* __restrict__ layer_gw, int M, int slot, int layer)
{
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
    uint8_t* A_stage = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int A_addr = smem + 1024;
    uint8_t* B_stage = reinterpret_cast<uint8_t*>(smem_raw + 50176);
    const int B_addr = smem + 50176;
    uint8_t* SFA_slots = reinterpret_cast<uint8_t*>(smem_raw + 74752);
    const int SFA_addr = smem + 74752;
    uint8_t* SFB_slots = reinterpret_cast<uint8_t*>(smem_raw + 91136);
    const int SFB_addr = smem + 91136;

    // Mbarrier init (6 barriers at smem_raw[0..48))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 3 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            // empty: 3 barriers, init_count=8
            mbarrier_init(smem + 24, 8);
            mbarrier_init(smem + 32, 8);
            mbarrier_init(smem + 40, 8);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();
    int num_m_tiles = (M + 255) / 256;
    int total = num_m_tiles * 112;

    // ---- Warpgroup: 0 ----
    if (warp >= 0 && warp <= 3) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
        // ---- Role: producer ----
        if (warp == 0) {
            { // producer_main
                unsigned int load_stage = 0;
                unsigned int _phase_empty = 1;
                #pragma unroll 1
                for (int tile = bid; tile < total; tile += num_bids) {
                    int gm = 8;
                    int by_n = 0;
                    if (num_m_tiles <= 16) {
                        by_n = 1;
                        gm = 4;
                    }
                    int band_dim = ((by_n != 0) ? 112 : num_m_tiles);
                    int other = ((by_n != 0) ? num_m_tiles : 112);
                    int band = tile / (gm * other);
                    int rest = tile - band * (gm * other);
                    int band_len = ((band_dim - band * gm < gm) ? band_dim - band * gm : gm);
                    int inner = band * gm + rest % band_len;
                    int outer = rest / band_len;
                    int tile_m = ((by_n != 0) ? outer : inner);
                    int tile_n = ((by_n != 0) ? inner : outer);
                    if (elect_sync()) {
                        #pragma unroll 1
                        for (int kp = 0; kp < 10; kp++) {
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 36864);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), kp * 4 * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_2d_gmem2smem(SFA_addr + (unsigned int)((kp & 1) * 8192), (&SX), kp * 32, tile_m * 256, full_addr + (load_stage) * 8);
                            if (tile_n < 96) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), kp * 4 * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                                tma_3d_gmem2smem(SFB_addr + (unsigned int)((kp & 1) * 4096), (&SW0), kp * 32, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            }
                            if (tile_n >= 96) {
                                if (tile_n < 104) {
                                    tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W1), kp * 4 * 64, (tile_n - 96) * 128, slot, full_addr + (load_stage) * 8);
                                    tma_3d_gmem2smem(SFB_addr + (unsigned int)((kp & 1) * 4096), (&SW1), kp * 32, (tile_n - 96) * 128, slot, full_addr + (load_stage) * 8);
                                }
                            }
                            if (tile_n >= 104) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W2), kp * 4 * 64, (tile_n - 104) * 128, slot, full_addr + (load_stage) * 8);
                                tma_3d_gmem2smem(SFB_addr + (unsigned int)((kp & 1) * 4096), (&SW2), kp * 32, (tile_n - 104) * 128, slot, full_addr + (load_stage) * 8);
                            }
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 1) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            if (tile_n < 96) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), (kp * 4 + 1) * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            }
                            if (tile_n >= 96) {
                                if (tile_n < 104) {
                                    tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W1), (kp * 4 + 1) * 64, (tile_n - 96) * 128, slot, full_addr + (load_stage) * 8);
                                }
                            }
                            if (tile_n >= 104) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W2), (kp * 4 + 1) * 64, (tile_n - 104) * 128, slot, full_addr + (load_stage) * 8);
                            }
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 2) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            if (tile_n < 96) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), (kp * 4 + 2) * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            }
                            if (tile_n >= 96) {
                                if (tile_n < 104) {
                                    tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W1), (kp * 4 + 2) * 64, (tile_n - 96) * 128, slot, full_addr + (load_stage) * 8);
                                }
                            }
                            if (tile_n >= 104) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W2), (kp * 4 + 2) * 64, (tile_n - 104) * 128, slot, full_addr + (load_stage) * 8);
                            }
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 3) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            if (tile_n < 96) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), (kp * 4 + 3) * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            }
                            if (tile_n >= 96) {
                                if (tile_n < 104) {
                                    tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W1), (kp * 4 + 3) * 64, (tile_n - 96) * 128, slot, full_addr + (load_stage) * 8);
                                }
                            }
                            if (tile_n >= 104) {
                                tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W2), (kp * 4 + 3) * 64, (tile_n - 104) * 128, slot, full_addr + (load_stage) * 8);
                            }
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                        }
                    }
                }
            }
        // ---- Role: idle ----
        } else if (warp >= 1 && warp <= 3) {
            // idle — no tasks assigned
        }
    }
    // ---- Role: mma ----
    if (warp >= 4 && warp <= 11) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 224;");
        { // mma_main
            unsigned int mma_stage = 0;
            int warp_id_in_role = warp - 4;
            int warp_1 = warp_id_in_role;
            int warp_m = warp_1 % 4;
            int warp_n = warp_1 / 4;
            alignas(8) float accum[128];
            alignas(8) unsigned int a_frag[16];
            alignas(8) unsigned int b_frag[16];
            alignas(8) unsigned int sfa[4];
            alignas(8) unsigned int sfb[8];
            alignas(8) unsigned int words[8];
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int tile_1 = bid; tile_1 < total; tile_1 += num_bids) {
                int gm_1 = 8;
                int by_n_1 = 0;
                if (num_m_tiles <= 16) {
                    by_n_1 = 1;
                    gm_1 = 4;
                }
                int band_dim_1 = ((by_n_1 != 0) ? 112 : num_m_tiles);
                int other_1 = ((by_n_1 != 0) ? num_m_tiles : 112);
                int band_1 = tile_1 / (gm_1 * other_1);
                int rest_1 = tile_1 - band_1 * (gm_1 * other_1);
                int band_len_1 = ((band_dim_1 - band_1 * gm_1 < gm_1) ? band_dim_1 - band_1 * gm_1 : gm_1);
                int inner_1 = band_1 * gm_1 + rest_1 % band_len_1;
                int outer_1 = rest_1 / band_len_1;
                int tile_m_1 = ((by_n_1 != 0) ? outer_1 : inner_1);
                int tile_n_1 = ((by_n_1 != 0) ? inner_1 : outer_1);
                #pragma unroll
                for (int r = 0; r < 128; r++) {
                    accum[r] = 0.0f;
                }
                #pragma unroll 1
                for (int kp_1 = 0; kp_1 < 10; kp_1++) {
                    #pragma unroll 1
                    for (int sub = 0; sub < 4; sub++) {
                        mbarrier_wait_hint(full_addr + (mma_stage) * 8, _phase_full, 10000000);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 4) * 16 ^ (warp_m * 64 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_0 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_0 = ((_mma_sf_lane_0 >> 2) + ((_mma_sf_lane_0 & 1u) << 3));
                            uint32_t _mma_sf_addr_0 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + warp_m * 64 * 32 + sub * 2 * 4)) + _mma_sf_row_0 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[0]) : "r"(_mma_sf_addr_0) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[4]), "=r"(a_frag[5]), "=r"(a_frag[6]), "=r"(a_frag[7])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 4) * 16 ^ (warp_m * 64 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_1 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_1 = ((_mma_sf_lane_1 >> 2) + ((_mma_sf_lane_1 & 1u) << 3));
                            uint32_t _mma_sf_addr_1 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + (warp_m * 64 + 16) * 32 + sub * 2 * 4)) + _mma_sf_row_1 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[1]) : "r"(_mma_sf_addr_1) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[8]), "=r"(a_frag[9]), "=r"(a_frag[10]), "=r"(a_frag[11])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 4) * 16 ^ (warp_m * 64 + 32 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_2 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_2 = ((_mma_sf_lane_2 >> 2) + ((_mma_sf_lane_2 & 1u) << 3));
                            uint32_t _mma_sf_addr_2 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + (warp_m * 64 + 32) * 32 + sub * 2 * 4)) + _mma_sf_row_2 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[2]) : "r"(_mma_sf_addr_2) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[12]), "=r"(a_frag[13]), "=r"(a_frag[14]), "=r"(a_frag[15])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + 48 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 4) * 16 ^ (warp_m * 64 + 48 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_3 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_3 = ((_mma_sf_lane_3 >> 2) + ((_mma_sf_lane_3 & 1u) << 3));
                            uint32_t _mma_sf_addr_3 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + (warp_m * 64 + 48) * 32 + sub * 2 * 4)) + _mma_sf_row_3 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[3]) : "r"(_mma_sf_addr_3) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (warp_n * 64 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (warp_n * 64 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[8]), "=r"(b_frag[9]), "=r"(b_frag[10]), "=r"(b_frag[11])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (warp_n * 64 + 32 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[12]), "=r"(b_frag[13]), "=r"(b_frag[14]), "=r"(b_frag[15])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + 48 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (warp_n * 64 + 48 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_4 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_4 = (_mma_sf_lane_4 >> 2);
                            uint32_t _mma_sf_addr_4 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + warp_n * 64 * 32 + sub * 2 * 4)) + _mma_sf_row_4 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[0]) : "r"(_mma_sf_addr_4) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_5 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_5 = (_mma_sf_lane_5 >> 2);
                            uint32_t _mma_sf_addr_5 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 8) * 32 + sub * 2 * 4)) + _mma_sf_row_5 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[1]) : "r"(_mma_sf_addr_5) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_6 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_6 = (_mma_sf_lane_6 >> 2);
                            uint32_t _mma_sf_addr_6 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 16) * 32 + sub * 2 * 4)) + _mma_sf_row_6 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[2]) : "r"(_mma_sf_addr_6) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_7 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_7 = (_mma_sf_lane_7 >> 2);
                            uint32_t _mma_sf_addr_7 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 24) * 32 + sub * 2 * 4)) + _mma_sf_row_7 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[3]) : "r"(_mma_sf_addr_7) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_8 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_8 = (_mma_sf_lane_8 >> 2);
                            uint32_t _mma_sf_addr_8 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 32) * 32 + sub * 2 * 4)) + _mma_sf_row_8 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[4]) : "r"(_mma_sf_addr_8) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_9 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_9 = (_mma_sf_lane_9 >> 2);
                            uint32_t _mma_sf_addr_9 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 40) * 32 + sub * 2 * 4)) + _mma_sf_row_9 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[5]) : "r"(_mma_sf_addr_9) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_10 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_10 = (_mma_sf_lane_10 >> 2);
                            uint32_t _mma_sf_addr_10 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 48) * 32 + sub * 2 * 4)) + _mma_sf_row_10 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[6]) : "r"(_mma_sf_addr_10) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_11 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_11 = (_mma_sf_lane_11 >> 2);
                            uint32_t _mma_sf_addr_11 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 56) * 32 + sub * 2 * 4)) + _mma_sf_row_11 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[7]) : "r"(_mma_sf_addr_11) : "memory");
                        }
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[12]), "+f"(accum[(12) + 1]), "+f"(accum[(12) + 2]), "+f"(accum[(12) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[16]), "+f"(accum[(16) + 1]), "+f"(accum[(16) + 2]), "+f"(accum[(16) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[20]), "+f"(accum[(20) + 1]), "+f"(accum[(20) + 2]), "+f"(accum[(20) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[24]), "+f"(accum[(24) + 1]), "+f"(accum[(24) + 2]), "+f"(accum[(24) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[28]), "+f"(accum[(28) + 1]), "+f"(accum[(28) + 2]), "+f"(accum[(28) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[32]), "+f"(accum[(32) + 1]), "+f"(accum[(32) + 2]), "+f"(accum[(32) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[36]), "+f"(accum[(36) + 1]), "+f"(accum[(36) + 2]), "+f"(accum[(36) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[40]), "+f"(accum[(40) + 1]), "+f"(accum[(40) + 2]), "+f"(accum[(40) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[44]), "+f"(accum[(44) + 1]), "+f"(accum[(44) + 2]), "+f"(accum[(44) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[48]), "+f"(accum[(48) + 1]), "+f"(accum[(48) + 2]), "+f"(accum[(48) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[52]), "+f"(accum[(52) + 1]), "+f"(accum[(52) + 2]), "+f"(accum[(52) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[56]), "+f"(accum[(56) + 1]), "+f"(accum[(56) + 2]), "+f"(accum[(56) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[60]), "+f"(accum[(60) + 1]), "+f"(accum[(60) + 2]), "+f"(accum[(60) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[64]), "+f"(accum[(64) + 1]), "+f"(accum[(64) + 2]), "+f"(accum[(64) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[68]), "+f"(accum[(68) + 1]), "+f"(accum[(68) + 2]), "+f"(accum[(68) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[72]), "+f"(accum[(72) + 1]), "+f"(accum[(72) + 2]), "+f"(accum[(72) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[76]), "+f"(accum[(76) + 1]), "+f"(accum[(76) + 2]), "+f"(accum[(76) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[80]), "+f"(accum[(80) + 1]), "+f"(accum[(80) + 2]), "+f"(accum[(80) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[84]), "+f"(accum[(84) + 1]), "+f"(accum[(84) + 2]), "+f"(accum[(84) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[88]), "+f"(accum[(88) + 1]), "+f"(accum[(88) + 2]), "+f"(accum[(88) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[92]), "+f"(accum[(92) + 1]), "+f"(accum[(92) + 2]), "+f"(accum[(92) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[96]), "+f"(accum[(96) + 1]), "+f"(accum[(96) + 2]), "+f"(accum[(96) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[100]), "+f"(accum[(100) + 1]), "+f"(accum[(100) + 2]), "+f"(accum[(100) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[104]), "+f"(accum[(104) + 1]), "+f"(accum[(104) + 2]), "+f"(accum[(104) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[108]), "+f"(accum[(108) + 1]), "+f"(accum[(108) + 2]), "+f"(accum[(108) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[112]), "+f"(accum[(112) + 1]), "+f"(accum[(112) + 2]), "+f"(accum[(112) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[116]), "+f"(accum[(116) + 1]), "+f"(accum[(116) + 2]), "+f"(accum[(116) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[120]), "+f"(accum[(120) + 1]), "+f"(accum[(120) + 2]), "+f"(accum[(120) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[124]), "+f"(accum[(124) + 1]), "+f"(accum[(124) + 2]), "+f"(accum[(124) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[0]), "=r"(a_frag[1]), "=r"(a_frag[2]), "=r"(a_frag[3])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 4) * 16 ^ (warp_m * 64 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_12 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_12 = ((_mma_sf_lane_12 >> 2) + ((_mma_sf_lane_12 & 1u) << 3));
                            uint32_t _mma_sf_addr_12 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + warp_m * 64 * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_12 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[0]) : "r"(_mma_sf_addr_12) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[4]), "=r"(a_frag[5]), "=r"(a_frag[6]), "=r"(a_frag[7])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + 16 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 4) * 16 ^ (warp_m * 64 + 16 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_13 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_13 = ((_mma_sf_lane_13 >> 2) + ((_mma_sf_lane_13 & 1u) << 3));
                            uint32_t _mma_sf_addr_13 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + (warp_m * 64 + 16) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_13 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[1]) : "r"(_mma_sf_addr_13) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[8]), "=r"(a_frag[9]), "=r"(a_frag[10]), "=r"(a_frag[11])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + 32 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 4) * 16 ^ (warp_m * 64 + 32 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_14 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_14 = ((_mma_sf_lane_14 >> 2) + ((_mma_sf_lane_14 & 1u) << 3));
                            uint32_t _mma_sf_addr_14 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + (warp_m * 64 + 32) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_14 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[2]) : "r"(_mma_sf_addr_14) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(a_frag[12]), "=r"(a_frag[13]), "=r"(a_frag[14]), "=r"(a_frag[15])
                            : "r"(A_addr + mma_stage * 16384 + (unsigned int)((warp_m * 64 + 48 + (lane >> 3 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 4) * 16 ^ (warp_m * 64 + 48 + (lane >> 3 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_15 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_15 = ((_mma_sf_lane_15 >> 2) + ((_mma_sf_lane_15 & 1u) << 3));
                            uint32_t _mma_sf_addr_15 = (uint32_t)(SFA_addr + (unsigned int)((kp_1 & 1) * 8192 + (warp_m * 64 + 48) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_15 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfa[3]) : "r"(_mma_sf_addr_15) : "memory");
                        }
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[0]), "=r"(b_frag[1]), "=r"(b_frag[2]), "=r"(b_frag[3])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (warp_n * 64 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (warp_n * 64 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[8]), "=r"(b_frag[9]), "=r"(b_frag[10]), "=r"(b_frag[11])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (warp_n * 64 + 32 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[12]), "=r"(b_frag[13]), "=r"(b_frag[14]), "=r"(b_frag[15])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 64 + 48 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (warp_n * 64 + 48 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_16 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_16 = (_mma_sf_lane_16 >> 2);
                            uint32_t _mma_sf_addr_16 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + warp_n * 64 * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_16 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[0]) : "r"(_mma_sf_addr_16) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_17 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_17 = (_mma_sf_lane_17 >> 2);
                            uint32_t _mma_sf_addr_17 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 8) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_17 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[1]) : "r"(_mma_sf_addr_17) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_18 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_18 = (_mma_sf_lane_18 >> 2);
                            uint32_t _mma_sf_addr_18 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 16) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_18 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[2]) : "r"(_mma_sf_addr_18) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_19 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_19 = (_mma_sf_lane_19 >> 2);
                            uint32_t _mma_sf_addr_19 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 24) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_19 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[3]) : "r"(_mma_sf_addr_19) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_20 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_20 = (_mma_sf_lane_20 >> 2);
                            uint32_t _mma_sf_addr_20 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 32) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_20 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[4]) : "r"(_mma_sf_addr_20) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_21 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_21 = (_mma_sf_lane_21 >> 2);
                            uint32_t _mma_sf_addr_21 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 40) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_21 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[5]) : "r"(_mma_sf_addr_21) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_22 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_22 = (_mma_sf_lane_22 >> 2);
                            uint32_t _mma_sf_addr_22 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 48) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_22 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[6]) : "r"(_mma_sf_addr_22) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_23 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_23 = (_mma_sf_lane_23 >> 2);
                            uint32_t _mma_sf_addr_23 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 64 + 56) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_23 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[7]) : "r"(_mma_sf_addr_23) : "memory");
                        }
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[0]), "+f"(accum[1]), "+f"(accum[2]), "+f"(accum[3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[4]), "+f"(accum[(4) + 1]), "+f"(accum[(4) + 2]), "+f"(accum[(4) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[8]), "+f"(accum[(8) + 1]), "+f"(accum[(8) + 2]), "+f"(accum[(8) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[12]), "+f"(accum[(12) + 1]), "+f"(accum[(12) + 2]), "+f"(accum[(12) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[16]), "+f"(accum[(16) + 1]), "+f"(accum[(16) + 2]), "+f"(accum[(16) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[20]), "+f"(accum[(20) + 1]), "+f"(accum[(20) + 2]), "+f"(accum[(20) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[24]), "+f"(accum[(24) + 1]), "+f"(accum[(24) + 2]), "+f"(accum[(24) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[28]), "+f"(accum[(28) + 1]), "+f"(accum[(28) + 2]), "+f"(accum[(28) + 3])
                            : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[0])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[32]), "+f"(accum[(32) + 1]), "+f"(accum[(32) + 2]), "+f"(accum[(32) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[36]), "+f"(accum[(36) + 1]), "+f"(accum[(36) + 2]), "+f"(accum[(36) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[40]), "+f"(accum[(40) + 1]), "+f"(accum[(40) + 2]), "+f"(accum[(40) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[44]), "+f"(accum[(44) + 1]), "+f"(accum[(44) + 2]), "+f"(accum[(44) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[48]), "+f"(accum[(48) + 1]), "+f"(accum[(48) + 2]), "+f"(accum[(48) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[52]), "+f"(accum[(52) + 1]), "+f"(accum[(52) + 2]), "+f"(accum[(52) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[56]), "+f"(accum[(56) + 1]), "+f"(accum[(56) + 2]), "+f"(accum[(56) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[60]), "+f"(accum[(60) + 1]), "+f"(accum[(60) + 2]), "+f"(accum[(60) + 3])
                            : "r"(a_frag[4]), "r"(a_frag[(4) + 1]), "r"(a_frag[(4) + 2]), "r"(a_frag[(4) + 3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[1])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[64]), "+f"(accum[(64) + 1]), "+f"(accum[(64) + 2]), "+f"(accum[(64) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[68]), "+f"(accum[(68) + 1]), "+f"(accum[(68) + 2]), "+f"(accum[(68) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[72]), "+f"(accum[(72) + 1]), "+f"(accum[(72) + 2]), "+f"(accum[(72) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[76]), "+f"(accum[(76) + 1]), "+f"(accum[(76) + 2]), "+f"(accum[(76) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[80]), "+f"(accum[(80) + 1]), "+f"(accum[(80) + 2]), "+f"(accum[(80) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[84]), "+f"(accum[(84) + 1]), "+f"(accum[(84) + 2]), "+f"(accum[(84) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[88]), "+f"(accum[(88) + 1]), "+f"(accum[(88) + 2]), "+f"(accum[(88) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[92]), "+f"(accum[(92) + 1]), "+f"(accum[(92) + 2]), "+f"(accum[(92) + 3])
                            : "r"(a_frag[8]), "r"(a_frag[(8) + 1]), "r"(a_frag[(8) + 2]), "r"(a_frag[(8) + 3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[2])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[96]), "+f"(accum[(96) + 1]), "+f"(accum[(96) + 2]), "+f"(accum[(96) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[0]), "r"(b_frag[1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[0])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[100]), "+f"(accum[(100) + 1]), "+f"(accum[(100) + 2]), "+f"(accum[(100) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[2]), "r"(b_frag[(2) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[1])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[104]), "+f"(accum[(104) + 1]), "+f"(accum[(104) + 2]), "+f"(accum[(104) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[4]), "r"(b_frag[(4) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[2])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[108]), "+f"(accum[(108) + 1]), "+f"(accum[(108) + 2]), "+f"(accum[(108) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[6]), "r"(b_frag[(6) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[3])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[112]), "+f"(accum[(112) + 1]), "+f"(accum[(112) + 2]), "+f"(accum[(112) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[8]), "r"(b_frag[(8) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[4])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[116]), "+f"(accum[(116) + 1]), "+f"(accum[(116) + 2]), "+f"(accum[(116) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[10]), "r"(b_frag[(10) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[5])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[120]), "+f"(accum[(120) + 1]), "+f"(accum[(120) + 2]), "+f"(accum[(120) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[12]), "r"(b_frag[(12) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[6])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
                            : "+f"(accum[124]), "+f"(accum[(124) + 1]), "+f"(accum[(124) + 2]), "+f"(accum[(124) + 3])
                            : "r"(a_frag[12]), "r"(a_frag[(12) + 1]), "r"(a_frag[(12) + 2]), "r"(a_frag[(12) + 3]), "r"(b_frag[14]), "r"(b_frag[(14) + 1]), "r"((uint32_t)(sfa[3])), "h"((uint16_t)0), "h"((uint16_t)0), "r"((uint32_t)(sfb[7])), "h"((uint16_t)0), "h"((uint16_t)0));
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        __syncwarp();
                        if (elect_sync()) {
                            mbarrier_arrive(empty_addr + (mma_stage) * 8);
                        }
                        mma_stage += 1;
                        if (mma_stage == 3) { mma_stage = 0; _phase_full ^= 1; }
                    }
                }
                int entry = 0;
                int n_tile = tile_n_1;
                if (tile_n_1 >= 96) {
                    entry = 1;
                    n_tile = tile_n_1 - 96;
                }
                if (tile_n_1 >= 104) {
                    entry = 2;
                    n_tile = tile_n_1 - 104;
                }
                float scale = layer_gx[layer * 8 + entry] * layer_gw[layer * 8 + entry];
                int limit = ((1) ? M : ((scale < -1.0f) ? M : 0));
                if (tile_n_1 < 96) {
                    int row0 = tile_m_1 * 256 + warp_m * 64 + (lane >> 2);
                    int col0 = n_tile * 128 + warp_n * 64 + (lane & 3) * 8;
                    uint32_t _cvt_rn_f16x2_f32_24;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_24) : "f"(accum[1] * scale), "f"(accum[0] * scale));
                    words[0] = _cvt_rn_f16x2_f32_24;
                    uint32_t _cvt_rn_f16x2_f32_25;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_25) : "f"(accum[5] * scale), "f"(accum[4] * scale));
                    words[1] = _cvt_rn_f16x2_f32_25;
                    uint32_t _cvt_rn_f16x2_f32_26;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_26) : "f"(accum[9] * scale), "f"(accum[8] * scale));
                    words[2] = _cvt_rn_f16x2_f32_26;
                    uint32_t _cvt_rn_f16x2_f32_27;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_27) : "f"(accum[13] * scale), "f"(accum[12] * scale));
                    words[3] = _cvt_rn_f16x2_f32_27;
                    uint32_t _cvt_rn_f16x2_f32_28;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_28) : "f"(accum[17] * scale), "f"(accum[16] * scale));
                    words[4] = _cvt_rn_f16x2_f32_28;
                    uint32_t _cvt_rn_f16x2_f32_29;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_29) : "f"(accum[21] * scale), "f"(accum[20] * scale));
                    words[5] = _cvt_rn_f16x2_f32_29;
                    uint32_t _cvt_rn_f16x2_f32_30;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_30) : "f"(accum[25] * scale), "f"(accum[24] * scale));
                    words[6] = _cvt_rn_f16x2_f32_30;
                    uint32_t _cvt_rn_f16x2_f32_31;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_31) : "f"(accum[29] * scale), "f"(accum[28] * scale));
                    words[7] = _cvt_rn_f16x2_f32_31;
                    unsigned int flag_0 = lane & 1;
                    unsigned int sent_0 = ((flag_0 != 0) ? words[0] : words[1]);
                    unsigned int got_0 = __shfl_xor_sync(0xFFFFFFFF, sent_0, 1);
                    unsigned int kept_lo_0 = ((flag_0 != 0) ? got_0 : words[0]);
                    unsigned int kept_hi_0 = ((flag_0 != 0) ? words[1] : got_0);
                    words[0] = kept_lo_0;
                    words[1] = kept_hi_0;
                    unsigned int sent_1 = ((flag_0 != 0) ? words[2] : words[3]);
                    unsigned int got_1 = __shfl_xor_sync(0xFFFFFFFF, sent_1, 1);
                    unsigned int kept_lo_1 = ((flag_0 != 0) ? got_1 : words[2]);
                    unsigned int kept_hi_1 = ((flag_0 != 0) ? words[3] : got_1);
                    words[2] = kept_lo_1;
                    words[3] = kept_hi_1;
                    unsigned int flag_1 = lane >> 1 & 1;
                    unsigned int sent_2 = ((flag_1 != 0) ? words[0] : words[2]);
                    unsigned int got_2 = __shfl_xor_sync(0xFFFFFFFF, sent_2, 2);
                    unsigned int kept_lo_2 = ((flag_1 != 0) ? got_2 : words[0]);
                    unsigned int kept_hi_2 = ((flag_1 != 0) ? words[2] : got_2);
                    words[0] = kept_lo_2;
                    words[2] = kept_hi_2;
                    unsigned int sent_3 = ((flag_1 != 0) ? words[1] : words[3]);
                    unsigned int got_3 = __shfl_xor_sync(0xFFFFFFFF, sent_3, 2);
                    unsigned int kept_lo_3 = ((flag_1 != 0) ? got_3 : words[1]);
                    unsigned int kept_hi_3 = ((flag_1 != 0) ? words[3] : got_3);
                    words[1] = kept_lo_3;
                    words[3] = kept_hi_3;
                    if (row0 < limit) {
                        reinterpret_cast<int4*>(y0 + (row0 * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_2 = lane & 1;
                    unsigned int sent_4 = ((flag_2 != 0) ? words[4] : words[5]);
                    unsigned int got_4 = __shfl_xor_sync(0xFFFFFFFF, sent_4, 1);
                    unsigned int kept_lo_4 = ((flag_2 != 0) ? got_4 : words[4]);
                    unsigned int kept_hi_4 = ((flag_2 != 0) ? words[5] : got_4);
                    words[4] = kept_lo_4;
                    words[5] = kept_hi_4;
                    unsigned int sent_5 = ((flag_2 != 0) ? words[6] : words[7]);
                    unsigned int got_5 = __shfl_xor_sync(0xFFFFFFFF, sent_5, 1);
                    unsigned int kept_lo_5 = ((flag_2 != 0) ? got_5 : words[6]);
                    unsigned int kept_hi_5 = ((flag_2 != 0) ? words[7] : got_5);
                    words[6] = kept_lo_5;
                    words[7] = kept_hi_5;
                    unsigned int flag_3 = lane >> 1 & 1;
                    unsigned int sent_6 = ((flag_3 != 0) ? words[4] : words[6]);
                    unsigned int got_6 = __shfl_xor_sync(0xFFFFFFFF, sent_6, 2);
                    unsigned int kept_lo_6 = ((flag_3 != 0) ? got_6 : words[4]);
                    unsigned int kept_hi_6 = ((flag_3 != 0) ? words[6] : got_6);
                    words[4] = kept_lo_6;
                    words[6] = kept_hi_6;
                    unsigned int sent_7 = ((flag_3 != 0) ? words[5] : words[7]);
                    unsigned int got_7 = __shfl_xor_sync(0xFFFFFFFF, sent_7, 2);
                    unsigned int kept_lo_7 = ((flag_3 != 0) ? got_7 : words[5]);
                    unsigned int kept_hi_7 = ((flag_3 != 0) ? words[7] : got_7);
                    words[5] = kept_lo_7;
                    words[7] = kept_hi_7;
                    if (row0 < limit) {
                        reinterpret_cast<int4*>(y0 + (row0 * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_32;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_32) : "f"(accum[3] * scale), "f"(accum[2] * scale));
                    words[0] = _cvt_rn_f16x2_f32_32;
                    uint32_t _cvt_rn_f16x2_f32_33;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_33) : "f"(accum[7] * scale), "f"(accum[6] * scale));
                    words[1] = _cvt_rn_f16x2_f32_33;
                    uint32_t _cvt_rn_f16x2_f32_34;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_34) : "f"(accum[11] * scale), "f"(accum[10] * scale));
                    words[2] = _cvt_rn_f16x2_f32_34;
                    uint32_t _cvt_rn_f16x2_f32_35;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_35) : "f"(accum[15] * scale), "f"(accum[14] * scale));
                    words[3] = _cvt_rn_f16x2_f32_35;
                    uint32_t _cvt_rn_f16x2_f32_36;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_36) : "f"(accum[19] * scale), "f"(accum[18] * scale));
                    words[4] = _cvt_rn_f16x2_f32_36;
                    uint32_t _cvt_rn_f16x2_f32_37;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_37) : "f"(accum[23] * scale), "f"(accum[22] * scale));
                    words[5] = _cvt_rn_f16x2_f32_37;
                    uint32_t _cvt_rn_f16x2_f32_38;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_38) : "f"(accum[27] * scale), "f"(accum[26] * scale));
                    words[6] = _cvt_rn_f16x2_f32_38;
                    uint32_t _cvt_rn_f16x2_f32_39;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_39) : "f"(accum[31] * scale), "f"(accum[30] * scale));
                    words[7] = _cvt_rn_f16x2_f32_39;
                    unsigned int flag_4 = lane & 1;
                    unsigned int sent_8 = ((flag_4 != 0) ? words[0] : words[1]);
                    unsigned int got_8 = __shfl_xor_sync(0xFFFFFFFF, sent_8, 1);
                    unsigned int kept_lo_8 = ((flag_4 != 0) ? got_8 : words[0]);
                    unsigned int kept_hi_8 = ((flag_4 != 0) ? words[1] : got_8);
                    words[0] = kept_lo_8;
                    words[1] = kept_hi_8;
                    unsigned int sent_9 = ((flag_4 != 0) ? words[2] : words[3]);
                    unsigned int got_9 = __shfl_xor_sync(0xFFFFFFFF, sent_9, 1);
                    unsigned int kept_lo_9 = ((flag_4 != 0) ? got_9 : words[2]);
                    unsigned int kept_hi_9 = ((flag_4 != 0) ? words[3] : got_9);
                    words[2] = kept_lo_9;
                    words[3] = kept_hi_9;
                    unsigned int flag_5 = lane >> 1 & 1;
                    unsigned int sent_10 = ((flag_5 != 0) ? words[0] : words[2]);
                    unsigned int got_10 = __shfl_xor_sync(0xFFFFFFFF, sent_10, 2);
                    unsigned int kept_lo_10 = ((flag_5 != 0) ? got_10 : words[0]);
                    unsigned int kept_hi_10 = ((flag_5 != 0) ? words[2] : got_10);
                    words[0] = kept_lo_10;
                    words[2] = kept_hi_10;
                    unsigned int sent_11 = ((flag_5 != 0) ? words[1] : words[3]);
                    unsigned int got_11 = __shfl_xor_sync(0xFFFFFFFF, sent_11, 2);
                    unsigned int kept_lo_11 = ((flag_5 != 0) ? got_11 : words[1]);
                    unsigned int kept_hi_11 = ((flag_5 != 0) ? words[3] : got_11);
                    words[1] = kept_lo_11;
                    words[3] = kept_hi_11;
                    if (row0 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 8) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_6 = lane & 1;
                    unsigned int sent_12 = ((flag_6 != 0) ? words[4] : words[5]);
                    unsigned int got_12 = __shfl_xor_sync(0xFFFFFFFF, sent_12, 1);
                    unsigned int kept_lo_12 = ((flag_6 != 0) ? got_12 : words[4]);
                    unsigned int kept_hi_12 = ((flag_6 != 0) ? words[5] : got_12);
                    words[4] = kept_lo_12;
                    words[5] = kept_hi_12;
                    unsigned int sent_13 = ((flag_6 != 0) ? words[6] : words[7]);
                    unsigned int got_13 = __shfl_xor_sync(0xFFFFFFFF, sent_13, 1);
                    unsigned int kept_lo_13 = ((flag_6 != 0) ? got_13 : words[6]);
                    unsigned int kept_hi_13 = ((flag_6 != 0) ? words[7] : got_13);
                    words[6] = kept_lo_13;
                    words[7] = kept_hi_13;
                    unsigned int flag_7 = lane >> 1 & 1;
                    unsigned int sent_14 = ((flag_7 != 0) ? words[4] : words[6]);
                    unsigned int got_14 = __shfl_xor_sync(0xFFFFFFFF, sent_14, 2);
                    unsigned int kept_lo_14 = ((flag_7 != 0) ? got_14 : words[4]);
                    unsigned int kept_hi_14 = ((flag_7 != 0) ? words[6] : got_14);
                    words[4] = kept_lo_14;
                    words[6] = kept_hi_14;
                    unsigned int sent_15 = ((flag_7 != 0) ? words[5] : words[7]);
                    unsigned int got_15 = __shfl_xor_sync(0xFFFFFFFF, sent_15, 2);
                    unsigned int kept_lo_15 = ((flag_7 != 0) ? got_15 : words[5]);
                    unsigned int kept_hi_15 = ((flag_7 != 0) ? words[7] : got_15);
                    words[5] = kept_lo_15;
                    words[7] = kept_hi_15;
                    if (row0 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 8) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_40;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_40) : "f"(accum[33] * scale), "f"(accum[32] * scale));
                    words[0] = _cvt_rn_f16x2_f32_40;
                    uint32_t _cvt_rn_f16x2_f32_41;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_41) : "f"(accum[37] * scale), "f"(accum[36] * scale));
                    words[1] = _cvt_rn_f16x2_f32_41;
                    uint32_t _cvt_rn_f16x2_f32_42;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_42) : "f"(accum[41] * scale), "f"(accum[40] * scale));
                    words[2] = _cvt_rn_f16x2_f32_42;
                    uint32_t _cvt_rn_f16x2_f32_43;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_43) : "f"(accum[45] * scale), "f"(accum[44] * scale));
                    words[3] = _cvt_rn_f16x2_f32_43;
                    uint32_t _cvt_rn_f16x2_f32_44;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_44) : "f"(accum[49] * scale), "f"(accum[48] * scale));
                    words[4] = _cvt_rn_f16x2_f32_44;
                    uint32_t _cvt_rn_f16x2_f32_45;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_45) : "f"(accum[53] * scale), "f"(accum[52] * scale));
                    words[5] = _cvt_rn_f16x2_f32_45;
                    uint32_t _cvt_rn_f16x2_f32_46;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_46) : "f"(accum[57] * scale), "f"(accum[56] * scale));
                    words[6] = _cvt_rn_f16x2_f32_46;
                    uint32_t _cvt_rn_f16x2_f32_47;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_47) : "f"(accum[61] * scale), "f"(accum[60] * scale));
                    words[7] = _cvt_rn_f16x2_f32_47;
                    unsigned int flag_8 = lane & 1;
                    unsigned int sent_16 = ((flag_8 != 0) ? words[0] : words[1]);
                    unsigned int got_16 = __shfl_xor_sync(0xFFFFFFFF, sent_16, 1);
                    unsigned int kept_lo_16 = ((flag_8 != 0) ? got_16 : words[0]);
                    unsigned int kept_hi_16 = ((flag_8 != 0) ? words[1] : got_16);
                    words[0] = kept_lo_16;
                    words[1] = kept_hi_16;
                    unsigned int sent_17 = ((flag_8 != 0) ? words[2] : words[3]);
                    unsigned int got_17 = __shfl_xor_sync(0xFFFFFFFF, sent_17, 1);
                    unsigned int kept_lo_17 = ((flag_8 != 0) ? got_17 : words[2]);
                    unsigned int kept_hi_17 = ((flag_8 != 0) ? words[3] : got_17);
                    words[2] = kept_lo_17;
                    words[3] = kept_hi_17;
                    unsigned int flag_9 = lane >> 1 & 1;
                    unsigned int sent_18 = ((flag_9 != 0) ? words[0] : words[2]);
                    unsigned int got_18 = __shfl_xor_sync(0xFFFFFFFF, sent_18, 2);
                    unsigned int kept_lo_18 = ((flag_9 != 0) ? got_18 : words[0]);
                    unsigned int kept_hi_18 = ((flag_9 != 0) ? words[2] : got_18);
                    words[0] = kept_lo_18;
                    words[2] = kept_hi_18;
                    unsigned int sent_19 = ((flag_9 != 0) ? words[1] : words[3]);
                    unsigned int got_19 = __shfl_xor_sync(0xFFFFFFFF, sent_19, 2);
                    unsigned int kept_lo_19 = ((flag_9 != 0) ? got_19 : words[1]);
                    unsigned int kept_hi_19 = ((flag_9 != 0) ? words[3] : got_19);
                    words[1] = kept_lo_19;
                    words[3] = kept_hi_19;
                    if (row0 + 16 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 16) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_10 = lane & 1;
                    unsigned int sent_20 = ((flag_10 != 0) ? words[4] : words[5]);
                    unsigned int got_20 = __shfl_xor_sync(0xFFFFFFFF, sent_20, 1);
                    unsigned int kept_lo_20 = ((flag_10 != 0) ? got_20 : words[4]);
                    unsigned int kept_hi_20 = ((flag_10 != 0) ? words[5] : got_20);
                    words[4] = kept_lo_20;
                    words[5] = kept_hi_20;
                    unsigned int sent_21 = ((flag_10 != 0) ? words[6] : words[7]);
                    unsigned int got_21 = __shfl_xor_sync(0xFFFFFFFF, sent_21, 1);
                    unsigned int kept_lo_21 = ((flag_10 != 0) ? got_21 : words[6]);
                    unsigned int kept_hi_21 = ((flag_10 != 0) ? words[7] : got_21);
                    words[6] = kept_lo_21;
                    words[7] = kept_hi_21;
                    unsigned int flag_11 = lane >> 1 & 1;
                    unsigned int sent_22 = ((flag_11 != 0) ? words[4] : words[6]);
                    unsigned int got_22 = __shfl_xor_sync(0xFFFFFFFF, sent_22, 2);
                    unsigned int kept_lo_22 = ((flag_11 != 0) ? got_22 : words[4]);
                    unsigned int kept_hi_22 = ((flag_11 != 0) ? words[6] : got_22);
                    words[4] = kept_lo_22;
                    words[6] = kept_hi_22;
                    unsigned int sent_23 = ((flag_11 != 0) ? words[5] : words[7]);
                    unsigned int got_23 = __shfl_xor_sync(0xFFFFFFFF, sent_23, 2);
                    unsigned int kept_lo_23 = ((flag_11 != 0) ? got_23 : words[5]);
                    unsigned int kept_hi_23 = ((flag_11 != 0) ? words[7] : got_23);
                    words[5] = kept_lo_23;
                    words[7] = kept_hi_23;
                    if (row0 + 16 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 16) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_48;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_48) : "f"(accum[35] * scale), "f"(accum[34] * scale));
                    words[0] = _cvt_rn_f16x2_f32_48;
                    uint32_t _cvt_rn_f16x2_f32_49;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_49) : "f"(accum[39] * scale), "f"(accum[38] * scale));
                    words[1] = _cvt_rn_f16x2_f32_49;
                    uint32_t _cvt_rn_f16x2_f32_50;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_50) : "f"(accum[43] * scale), "f"(accum[42] * scale));
                    words[2] = _cvt_rn_f16x2_f32_50;
                    uint32_t _cvt_rn_f16x2_f32_51;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_51) : "f"(accum[47] * scale), "f"(accum[46] * scale));
                    words[3] = _cvt_rn_f16x2_f32_51;
                    uint32_t _cvt_rn_f16x2_f32_52;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_52) : "f"(accum[51] * scale), "f"(accum[50] * scale));
                    words[4] = _cvt_rn_f16x2_f32_52;
                    uint32_t _cvt_rn_f16x2_f32_53;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_53) : "f"(accum[55] * scale), "f"(accum[54] * scale));
                    words[5] = _cvt_rn_f16x2_f32_53;
                    uint32_t _cvt_rn_f16x2_f32_54;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_54) : "f"(accum[59] * scale), "f"(accum[58] * scale));
                    words[6] = _cvt_rn_f16x2_f32_54;
                    uint32_t _cvt_rn_f16x2_f32_55;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_55) : "f"(accum[63] * scale), "f"(accum[62] * scale));
                    words[7] = _cvt_rn_f16x2_f32_55;
                    unsigned int flag_12 = lane & 1;
                    unsigned int sent_24 = ((flag_12 != 0) ? words[0] : words[1]);
                    unsigned int got_24 = __shfl_xor_sync(0xFFFFFFFF, sent_24, 1);
                    unsigned int kept_lo_24 = ((flag_12 != 0) ? got_24 : words[0]);
                    unsigned int kept_hi_24 = ((flag_12 != 0) ? words[1] : got_24);
                    words[0] = kept_lo_24;
                    words[1] = kept_hi_24;
                    unsigned int sent_25 = ((flag_12 != 0) ? words[2] : words[3]);
                    unsigned int got_25 = __shfl_xor_sync(0xFFFFFFFF, sent_25, 1);
                    unsigned int kept_lo_25 = ((flag_12 != 0) ? got_25 : words[2]);
                    unsigned int kept_hi_25 = ((flag_12 != 0) ? words[3] : got_25);
                    words[2] = kept_lo_25;
                    words[3] = kept_hi_25;
                    unsigned int flag_13 = lane >> 1 & 1;
                    unsigned int sent_26 = ((flag_13 != 0) ? words[0] : words[2]);
                    unsigned int got_26 = __shfl_xor_sync(0xFFFFFFFF, sent_26, 2);
                    unsigned int kept_lo_26 = ((flag_13 != 0) ? got_26 : words[0]);
                    unsigned int kept_hi_26 = ((flag_13 != 0) ? words[2] : got_26);
                    words[0] = kept_lo_26;
                    words[2] = kept_hi_26;
                    unsigned int sent_27 = ((flag_13 != 0) ? words[1] : words[3]);
                    unsigned int got_27 = __shfl_xor_sync(0xFFFFFFFF, sent_27, 2);
                    unsigned int kept_lo_27 = ((flag_13 != 0) ? got_27 : words[1]);
                    unsigned int kept_hi_27 = ((flag_13 != 0) ? words[3] : got_27);
                    words[1] = kept_lo_27;
                    words[3] = kept_hi_27;
                    if (row0 + 16 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 16 + 8) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_14 = lane & 1;
                    unsigned int sent_28 = ((flag_14 != 0) ? words[4] : words[5]);
                    unsigned int got_28 = __shfl_xor_sync(0xFFFFFFFF, sent_28, 1);
                    unsigned int kept_lo_28 = ((flag_14 != 0) ? got_28 : words[4]);
                    unsigned int kept_hi_28 = ((flag_14 != 0) ? words[5] : got_28);
                    words[4] = kept_lo_28;
                    words[5] = kept_hi_28;
                    unsigned int sent_29 = ((flag_14 != 0) ? words[6] : words[7]);
                    unsigned int got_29 = __shfl_xor_sync(0xFFFFFFFF, sent_29, 1);
                    unsigned int kept_lo_29 = ((flag_14 != 0) ? got_29 : words[6]);
                    unsigned int kept_hi_29 = ((flag_14 != 0) ? words[7] : got_29);
                    words[6] = kept_lo_29;
                    words[7] = kept_hi_29;
                    unsigned int flag_15 = lane >> 1 & 1;
                    unsigned int sent_30 = ((flag_15 != 0) ? words[4] : words[6]);
                    unsigned int got_30 = __shfl_xor_sync(0xFFFFFFFF, sent_30, 2);
                    unsigned int kept_lo_30 = ((flag_15 != 0) ? got_30 : words[4]);
                    unsigned int kept_hi_30 = ((flag_15 != 0) ? words[6] : got_30);
                    words[4] = kept_lo_30;
                    words[6] = kept_hi_30;
                    unsigned int sent_31 = ((flag_15 != 0) ? words[5] : words[7]);
                    unsigned int got_31 = __shfl_xor_sync(0xFFFFFFFF, sent_31, 2);
                    unsigned int kept_lo_31 = ((flag_15 != 0) ? got_31 : words[5]);
                    unsigned int kept_hi_31 = ((flag_15 != 0) ? words[7] : got_31);
                    words[5] = kept_lo_31;
                    words[7] = kept_hi_31;
                    if (row0 + 16 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 16 + 8) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_56;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_56) : "f"(accum[65] * scale), "f"(accum[64] * scale));
                    words[0] = _cvt_rn_f16x2_f32_56;
                    uint32_t _cvt_rn_f16x2_f32_57;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_57) : "f"(accum[69] * scale), "f"(accum[68] * scale));
                    words[1] = _cvt_rn_f16x2_f32_57;
                    uint32_t _cvt_rn_f16x2_f32_58;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_58) : "f"(accum[73] * scale), "f"(accum[72] * scale));
                    words[2] = _cvt_rn_f16x2_f32_58;
                    uint32_t _cvt_rn_f16x2_f32_59;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_59) : "f"(accum[77] * scale), "f"(accum[76] * scale));
                    words[3] = _cvt_rn_f16x2_f32_59;
                    uint32_t _cvt_rn_f16x2_f32_60;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_60) : "f"(accum[81] * scale), "f"(accum[80] * scale));
                    words[4] = _cvt_rn_f16x2_f32_60;
                    uint32_t _cvt_rn_f16x2_f32_61;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_61) : "f"(accum[85] * scale), "f"(accum[84] * scale));
                    words[5] = _cvt_rn_f16x2_f32_61;
                    uint32_t _cvt_rn_f16x2_f32_62;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_62) : "f"(accum[89] * scale), "f"(accum[88] * scale));
                    words[6] = _cvt_rn_f16x2_f32_62;
                    uint32_t _cvt_rn_f16x2_f32_63;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_63) : "f"(accum[93] * scale), "f"(accum[92] * scale));
                    words[7] = _cvt_rn_f16x2_f32_63;
                    unsigned int flag_16 = lane & 1;
                    unsigned int sent_32 = ((flag_16 != 0) ? words[0] : words[1]);
                    unsigned int got_32 = __shfl_xor_sync(0xFFFFFFFF, sent_32, 1);
                    unsigned int kept_lo_32 = ((flag_16 != 0) ? got_32 : words[0]);
                    unsigned int kept_hi_32 = ((flag_16 != 0) ? words[1] : got_32);
                    words[0] = kept_lo_32;
                    words[1] = kept_hi_32;
                    unsigned int sent_33 = ((flag_16 != 0) ? words[2] : words[3]);
                    unsigned int got_33 = __shfl_xor_sync(0xFFFFFFFF, sent_33, 1);
                    unsigned int kept_lo_33 = ((flag_16 != 0) ? got_33 : words[2]);
                    unsigned int kept_hi_33 = ((flag_16 != 0) ? words[3] : got_33);
                    words[2] = kept_lo_33;
                    words[3] = kept_hi_33;
                    unsigned int flag_17 = lane >> 1 & 1;
                    unsigned int sent_34 = ((flag_17 != 0) ? words[0] : words[2]);
                    unsigned int got_34 = __shfl_xor_sync(0xFFFFFFFF, sent_34, 2);
                    unsigned int kept_lo_34 = ((flag_17 != 0) ? got_34 : words[0]);
                    unsigned int kept_hi_34 = ((flag_17 != 0) ? words[2] : got_34);
                    words[0] = kept_lo_34;
                    words[2] = kept_hi_34;
                    unsigned int sent_35 = ((flag_17 != 0) ? words[1] : words[3]);
                    unsigned int got_35 = __shfl_xor_sync(0xFFFFFFFF, sent_35, 2);
                    unsigned int kept_lo_35 = ((flag_17 != 0) ? got_35 : words[1]);
                    unsigned int kept_hi_35 = ((flag_17 != 0) ? words[3] : got_35);
                    words[1] = kept_lo_35;
                    words[3] = kept_hi_35;
                    if (row0 + 32 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 32) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_18 = lane & 1;
                    unsigned int sent_36 = ((flag_18 != 0) ? words[4] : words[5]);
                    unsigned int got_36 = __shfl_xor_sync(0xFFFFFFFF, sent_36, 1);
                    unsigned int kept_lo_36 = ((flag_18 != 0) ? got_36 : words[4]);
                    unsigned int kept_hi_36 = ((flag_18 != 0) ? words[5] : got_36);
                    words[4] = kept_lo_36;
                    words[5] = kept_hi_36;
                    unsigned int sent_37 = ((flag_18 != 0) ? words[6] : words[7]);
                    unsigned int got_37 = __shfl_xor_sync(0xFFFFFFFF, sent_37, 1);
                    unsigned int kept_lo_37 = ((flag_18 != 0) ? got_37 : words[6]);
                    unsigned int kept_hi_37 = ((flag_18 != 0) ? words[7] : got_37);
                    words[6] = kept_lo_37;
                    words[7] = kept_hi_37;
                    unsigned int flag_19 = lane >> 1 & 1;
                    unsigned int sent_38 = ((flag_19 != 0) ? words[4] : words[6]);
                    unsigned int got_38 = __shfl_xor_sync(0xFFFFFFFF, sent_38, 2);
                    unsigned int kept_lo_38 = ((flag_19 != 0) ? got_38 : words[4]);
                    unsigned int kept_hi_38 = ((flag_19 != 0) ? words[6] : got_38);
                    words[4] = kept_lo_38;
                    words[6] = kept_hi_38;
                    unsigned int sent_39 = ((flag_19 != 0) ? words[5] : words[7]);
                    unsigned int got_39 = __shfl_xor_sync(0xFFFFFFFF, sent_39, 2);
                    unsigned int kept_lo_39 = ((flag_19 != 0) ? got_39 : words[5]);
                    unsigned int kept_hi_39 = ((flag_19 != 0) ? words[7] : got_39);
                    words[5] = kept_lo_39;
                    words[7] = kept_hi_39;
                    if (row0 + 32 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 32) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_64;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_64) : "f"(accum[67] * scale), "f"(accum[66] * scale));
                    words[0] = _cvt_rn_f16x2_f32_64;
                    uint32_t _cvt_rn_f16x2_f32_65;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_65) : "f"(accum[71] * scale), "f"(accum[70] * scale));
                    words[1] = _cvt_rn_f16x2_f32_65;
                    uint32_t _cvt_rn_f16x2_f32_66;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_66) : "f"(accum[75] * scale), "f"(accum[74] * scale));
                    words[2] = _cvt_rn_f16x2_f32_66;
                    uint32_t _cvt_rn_f16x2_f32_67;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_67) : "f"(accum[79] * scale), "f"(accum[78] * scale));
                    words[3] = _cvt_rn_f16x2_f32_67;
                    uint32_t _cvt_rn_f16x2_f32_68;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_68) : "f"(accum[83] * scale), "f"(accum[82] * scale));
                    words[4] = _cvt_rn_f16x2_f32_68;
                    uint32_t _cvt_rn_f16x2_f32_69;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_69) : "f"(accum[87] * scale), "f"(accum[86] * scale));
                    words[5] = _cvt_rn_f16x2_f32_69;
                    uint32_t _cvt_rn_f16x2_f32_70;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_70) : "f"(accum[91] * scale), "f"(accum[90] * scale));
                    words[6] = _cvt_rn_f16x2_f32_70;
                    uint32_t _cvt_rn_f16x2_f32_71;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_71) : "f"(accum[95] * scale), "f"(accum[94] * scale));
                    words[7] = _cvt_rn_f16x2_f32_71;
                    unsigned int flag_20 = lane & 1;
                    unsigned int sent_40 = ((flag_20 != 0) ? words[0] : words[1]);
                    unsigned int got_40 = __shfl_xor_sync(0xFFFFFFFF, sent_40, 1);
                    unsigned int kept_lo_40 = ((flag_20 != 0) ? got_40 : words[0]);
                    unsigned int kept_hi_40 = ((flag_20 != 0) ? words[1] : got_40);
                    words[0] = kept_lo_40;
                    words[1] = kept_hi_40;
                    unsigned int sent_41 = ((flag_20 != 0) ? words[2] : words[3]);
                    unsigned int got_41 = __shfl_xor_sync(0xFFFFFFFF, sent_41, 1);
                    unsigned int kept_lo_41 = ((flag_20 != 0) ? got_41 : words[2]);
                    unsigned int kept_hi_41 = ((flag_20 != 0) ? words[3] : got_41);
                    words[2] = kept_lo_41;
                    words[3] = kept_hi_41;
                    unsigned int flag_21 = lane >> 1 & 1;
                    unsigned int sent_42 = ((flag_21 != 0) ? words[0] : words[2]);
                    unsigned int got_42 = __shfl_xor_sync(0xFFFFFFFF, sent_42, 2);
                    unsigned int kept_lo_42 = ((flag_21 != 0) ? got_42 : words[0]);
                    unsigned int kept_hi_42 = ((flag_21 != 0) ? words[2] : got_42);
                    words[0] = kept_lo_42;
                    words[2] = kept_hi_42;
                    unsigned int sent_43 = ((flag_21 != 0) ? words[1] : words[3]);
                    unsigned int got_43 = __shfl_xor_sync(0xFFFFFFFF, sent_43, 2);
                    unsigned int kept_lo_43 = ((flag_21 != 0) ? got_43 : words[1]);
                    unsigned int kept_hi_43 = ((flag_21 != 0) ? words[3] : got_43);
                    words[1] = kept_lo_43;
                    words[3] = kept_hi_43;
                    if (row0 + 32 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 32 + 8) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_22 = lane & 1;
                    unsigned int sent_44 = ((flag_22 != 0) ? words[4] : words[5]);
                    unsigned int got_44 = __shfl_xor_sync(0xFFFFFFFF, sent_44, 1);
                    unsigned int kept_lo_44 = ((flag_22 != 0) ? got_44 : words[4]);
                    unsigned int kept_hi_44 = ((flag_22 != 0) ? words[5] : got_44);
                    words[4] = kept_lo_44;
                    words[5] = kept_hi_44;
                    unsigned int sent_45 = ((flag_22 != 0) ? words[6] : words[7]);
                    unsigned int got_45 = __shfl_xor_sync(0xFFFFFFFF, sent_45, 1);
                    unsigned int kept_lo_45 = ((flag_22 != 0) ? got_45 : words[6]);
                    unsigned int kept_hi_45 = ((flag_22 != 0) ? words[7] : got_45);
                    words[6] = kept_lo_45;
                    words[7] = kept_hi_45;
                    unsigned int flag_23 = lane >> 1 & 1;
                    unsigned int sent_46 = ((flag_23 != 0) ? words[4] : words[6]);
                    unsigned int got_46 = __shfl_xor_sync(0xFFFFFFFF, sent_46, 2);
                    unsigned int kept_lo_46 = ((flag_23 != 0) ? got_46 : words[4]);
                    unsigned int kept_hi_46 = ((flag_23 != 0) ? words[6] : got_46);
                    words[4] = kept_lo_46;
                    words[6] = kept_hi_46;
                    unsigned int sent_47 = ((flag_23 != 0) ? words[5] : words[7]);
                    unsigned int got_47 = __shfl_xor_sync(0xFFFFFFFF, sent_47, 2);
                    unsigned int kept_lo_47 = ((flag_23 != 0) ? got_47 : words[5]);
                    unsigned int kept_hi_47 = ((flag_23 != 0) ? words[7] : got_47);
                    words[5] = kept_lo_47;
                    words[7] = kept_hi_47;
                    if (row0 + 32 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 32 + 8) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_72;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_72) : "f"(accum[97] * scale), "f"(accum[96] * scale));
                    words[0] = _cvt_rn_f16x2_f32_72;
                    uint32_t _cvt_rn_f16x2_f32_73;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_73) : "f"(accum[101] * scale), "f"(accum[100] * scale));
                    words[1] = _cvt_rn_f16x2_f32_73;
                    uint32_t _cvt_rn_f16x2_f32_74;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_74) : "f"(accum[105] * scale), "f"(accum[104] * scale));
                    words[2] = _cvt_rn_f16x2_f32_74;
                    uint32_t _cvt_rn_f16x2_f32_75;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_75) : "f"(accum[109] * scale), "f"(accum[108] * scale));
                    words[3] = _cvt_rn_f16x2_f32_75;
                    uint32_t _cvt_rn_f16x2_f32_76;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_76) : "f"(accum[113] * scale), "f"(accum[112] * scale));
                    words[4] = _cvt_rn_f16x2_f32_76;
                    uint32_t _cvt_rn_f16x2_f32_77;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_77) : "f"(accum[117] * scale), "f"(accum[116] * scale));
                    words[5] = _cvt_rn_f16x2_f32_77;
                    uint32_t _cvt_rn_f16x2_f32_78;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_78) : "f"(accum[121] * scale), "f"(accum[120] * scale));
                    words[6] = _cvt_rn_f16x2_f32_78;
                    uint32_t _cvt_rn_f16x2_f32_79;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_79) : "f"(accum[125] * scale), "f"(accum[124] * scale));
                    words[7] = _cvt_rn_f16x2_f32_79;
                    unsigned int flag_24 = lane & 1;
                    unsigned int sent_48 = ((flag_24 != 0) ? words[0] : words[1]);
                    unsigned int got_48 = __shfl_xor_sync(0xFFFFFFFF, sent_48, 1);
                    unsigned int kept_lo_48 = ((flag_24 != 0) ? got_48 : words[0]);
                    unsigned int kept_hi_48 = ((flag_24 != 0) ? words[1] : got_48);
                    words[0] = kept_lo_48;
                    words[1] = kept_hi_48;
                    unsigned int sent_49 = ((flag_24 != 0) ? words[2] : words[3]);
                    unsigned int got_49 = __shfl_xor_sync(0xFFFFFFFF, sent_49, 1);
                    unsigned int kept_lo_49 = ((flag_24 != 0) ? got_49 : words[2]);
                    unsigned int kept_hi_49 = ((flag_24 != 0) ? words[3] : got_49);
                    words[2] = kept_lo_49;
                    words[3] = kept_hi_49;
                    unsigned int flag_25 = lane >> 1 & 1;
                    unsigned int sent_50 = ((flag_25 != 0) ? words[0] : words[2]);
                    unsigned int got_50 = __shfl_xor_sync(0xFFFFFFFF, sent_50, 2);
                    unsigned int kept_lo_50 = ((flag_25 != 0) ? got_50 : words[0]);
                    unsigned int kept_hi_50 = ((flag_25 != 0) ? words[2] : got_50);
                    words[0] = kept_lo_50;
                    words[2] = kept_hi_50;
                    unsigned int sent_51 = ((flag_25 != 0) ? words[1] : words[3]);
                    unsigned int got_51 = __shfl_xor_sync(0xFFFFFFFF, sent_51, 2);
                    unsigned int kept_lo_51 = ((flag_25 != 0) ? got_51 : words[1]);
                    unsigned int kept_hi_51 = ((flag_25 != 0) ? words[3] : got_51);
                    words[1] = kept_lo_51;
                    words[3] = kept_hi_51;
                    if (row0 + 48 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 48) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_26 = lane & 1;
                    unsigned int sent_52 = ((flag_26 != 0) ? words[4] : words[5]);
                    unsigned int got_52 = __shfl_xor_sync(0xFFFFFFFF, sent_52, 1);
                    unsigned int kept_lo_52 = ((flag_26 != 0) ? got_52 : words[4]);
                    unsigned int kept_hi_52 = ((flag_26 != 0) ? words[5] : got_52);
                    words[4] = kept_lo_52;
                    words[5] = kept_hi_52;
                    unsigned int sent_53 = ((flag_26 != 0) ? words[6] : words[7]);
                    unsigned int got_53 = __shfl_xor_sync(0xFFFFFFFF, sent_53, 1);
                    unsigned int kept_lo_53 = ((flag_26 != 0) ? got_53 : words[6]);
                    unsigned int kept_hi_53 = ((flag_26 != 0) ? words[7] : got_53);
                    words[6] = kept_lo_53;
                    words[7] = kept_hi_53;
                    unsigned int flag_27 = lane >> 1 & 1;
                    unsigned int sent_54 = ((flag_27 != 0) ? words[4] : words[6]);
                    unsigned int got_54 = __shfl_xor_sync(0xFFFFFFFF, sent_54, 2);
                    unsigned int kept_lo_54 = ((flag_27 != 0) ? got_54 : words[4]);
                    unsigned int kept_hi_54 = ((flag_27 != 0) ? words[6] : got_54);
                    words[4] = kept_lo_54;
                    words[6] = kept_hi_54;
                    unsigned int sent_55 = ((flag_27 != 0) ? words[5] : words[7]);
                    unsigned int got_55 = __shfl_xor_sync(0xFFFFFFFF, sent_55, 2);
                    unsigned int kept_lo_55 = ((flag_27 != 0) ? got_55 : words[5]);
                    unsigned int kept_hi_55 = ((flag_27 != 0) ? words[7] : got_55);
                    words[5] = kept_lo_55;
                    words[7] = kept_hi_55;
                    if (row0 + 48 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 48) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_80;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_80) : "f"(accum[99] * scale), "f"(accum[98] * scale));
                    words[0] = _cvt_rn_f16x2_f32_80;
                    uint32_t _cvt_rn_f16x2_f32_81;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_81) : "f"(accum[103] * scale), "f"(accum[102] * scale));
                    words[1] = _cvt_rn_f16x2_f32_81;
                    uint32_t _cvt_rn_f16x2_f32_82;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_82) : "f"(accum[107] * scale), "f"(accum[106] * scale));
                    words[2] = _cvt_rn_f16x2_f32_82;
                    uint32_t _cvt_rn_f16x2_f32_83;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_83) : "f"(accum[111] * scale), "f"(accum[110] * scale));
                    words[3] = _cvt_rn_f16x2_f32_83;
                    uint32_t _cvt_rn_f16x2_f32_84;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_84) : "f"(accum[115] * scale), "f"(accum[114] * scale));
                    words[4] = _cvt_rn_f16x2_f32_84;
                    uint32_t _cvt_rn_f16x2_f32_85;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_85) : "f"(accum[119] * scale), "f"(accum[118] * scale));
                    words[5] = _cvt_rn_f16x2_f32_85;
                    uint32_t _cvt_rn_f16x2_f32_86;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_86) : "f"(accum[123] * scale), "f"(accum[122] * scale));
                    words[6] = _cvt_rn_f16x2_f32_86;
                    uint32_t _cvt_rn_f16x2_f32_87;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_87) : "f"(accum[127] * scale), "f"(accum[126] * scale));
                    words[7] = _cvt_rn_f16x2_f32_87;
                    unsigned int flag_28 = lane & 1;
                    unsigned int sent_56 = ((flag_28 != 0) ? words[0] : words[1]);
                    unsigned int got_56 = __shfl_xor_sync(0xFFFFFFFF, sent_56, 1);
                    unsigned int kept_lo_56 = ((flag_28 != 0) ? got_56 : words[0]);
                    unsigned int kept_hi_56 = ((flag_28 != 0) ? words[1] : got_56);
                    words[0] = kept_lo_56;
                    words[1] = kept_hi_56;
                    unsigned int sent_57 = ((flag_28 != 0) ? words[2] : words[3]);
                    unsigned int got_57 = __shfl_xor_sync(0xFFFFFFFF, sent_57, 1);
                    unsigned int kept_lo_57 = ((flag_28 != 0) ? got_57 : words[2]);
                    unsigned int kept_hi_57 = ((flag_28 != 0) ? words[3] : got_57);
                    words[2] = kept_lo_57;
                    words[3] = kept_hi_57;
                    unsigned int flag_29 = lane >> 1 & 1;
                    unsigned int sent_58 = ((flag_29 != 0) ? words[0] : words[2]);
                    unsigned int got_58 = __shfl_xor_sync(0xFFFFFFFF, sent_58, 2);
                    unsigned int kept_lo_58 = ((flag_29 != 0) ? got_58 : words[0]);
                    unsigned int kept_hi_58 = ((flag_29 != 0) ? words[2] : got_58);
                    words[0] = kept_lo_58;
                    words[2] = kept_hi_58;
                    unsigned int sent_59 = ((flag_29 != 0) ? words[1] : words[3]);
                    unsigned int got_59 = __shfl_xor_sync(0xFFFFFFFF, sent_59, 2);
                    unsigned int kept_lo_59 = ((flag_29 != 0) ? got_59 : words[1]);
                    unsigned int kept_hi_59 = ((flag_29 != 0) ? words[3] : got_59);
                    words[1] = kept_lo_59;
                    words[3] = kept_hi_59;
                    if (row0 + 48 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 48 + 8) * 12288 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_30 = lane & 1;
                    unsigned int sent_60 = ((flag_30 != 0) ? words[4] : words[5]);
                    unsigned int got_60 = __shfl_xor_sync(0xFFFFFFFF, sent_60, 1);
                    unsigned int kept_lo_60 = ((flag_30 != 0) ? got_60 : words[4]);
                    unsigned int kept_hi_60 = ((flag_30 != 0) ? words[5] : got_60);
                    words[4] = kept_lo_60;
                    words[5] = kept_hi_60;
                    unsigned int sent_61 = ((flag_30 != 0) ? words[6] : words[7]);
                    unsigned int got_61 = __shfl_xor_sync(0xFFFFFFFF, sent_61, 1);
                    unsigned int kept_lo_61 = ((flag_30 != 0) ? got_61 : words[6]);
                    unsigned int kept_hi_61 = ((flag_30 != 0) ? words[7] : got_61);
                    words[6] = kept_lo_61;
                    words[7] = kept_hi_61;
                    unsigned int flag_31 = lane >> 1 & 1;
                    unsigned int sent_62 = ((flag_31 != 0) ? words[4] : words[6]);
                    unsigned int got_62 = __shfl_xor_sync(0xFFFFFFFF, sent_62, 2);
                    unsigned int kept_lo_62 = ((flag_31 != 0) ? got_62 : words[4]);
                    unsigned int kept_hi_62 = ((flag_31 != 0) ? words[6] : got_62);
                    words[4] = kept_lo_62;
                    words[6] = kept_hi_62;
                    unsigned int sent_63 = ((flag_31 != 0) ? words[5] : words[7]);
                    unsigned int got_63 = __shfl_xor_sync(0xFFFFFFFF, sent_63, 2);
                    unsigned int kept_lo_63 = ((flag_31 != 0) ? got_63 : words[5]);
                    unsigned int kept_hi_63 = ((flag_31 != 0) ? words[7] : got_63);
                    words[5] = kept_lo_63;
                    words[7] = kept_hi_63;
                    if (row0 + 48 + 8 < limit) {
                        reinterpret_cast<int4*>(y0 + ((row0 + 48 + 8) * 12288 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                } else if (tile_n_1 < 104) {
                    int row0_1 = tile_m_1 * 256 + warp_m * 64 + (lane >> 2);
                    int col0_1 = n_tile * 128 + warp_n * 64 + (lane & 3) * 8;
                    uint32_t _cvt_rn_f16x2_f32_88;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_88) : "f"(accum[1] * scale), "f"(accum[0] * scale));
                    words[0] = _cvt_rn_f16x2_f32_88;
                    uint32_t _cvt_rn_f16x2_f32_89;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_89) : "f"(accum[5] * scale), "f"(accum[4] * scale));
                    words[1] = _cvt_rn_f16x2_f32_89;
                    uint32_t _cvt_rn_f16x2_f32_90;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_90) : "f"(accum[9] * scale), "f"(accum[8] * scale));
                    words[2] = _cvt_rn_f16x2_f32_90;
                    uint32_t _cvt_rn_f16x2_f32_91;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_91) : "f"(accum[13] * scale), "f"(accum[12] * scale));
                    words[3] = _cvt_rn_f16x2_f32_91;
                    uint32_t _cvt_rn_f16x2_f32_92;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_92) : "f"(accum[17] * scale), "f"(accum[16] * scale));
                    words[4] = _cvt_rn_f16x2_f32_92;
                    uint32_t _cvt_rn_f16x2_f32_93;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_93) : "f"(accum[21] * scale), "f"(accum[20] * scale));
                    words[5] = _cvt_rn_f16x2_f32_93;
                    uint32_t _cvt_rn_f16x2_f32_94;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_94) : "f"(accum[25] * scale), "f"(accum[24] * scale));
                    words[6] = _cvt_rn_f16x2_f32_94;
                    uint32_t _cvt_rn_f16x2_f32_95;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_95) : "f"(accum[29] * scale), "f"(accum[28] * scale));
                    words[7] = _cvt_rn_f16x2_f32_95;
                    unsigned int flag_32 = lane & 1;
                    unsigned int sent_64 = ((flag_32 != 0) ? words[0] : words[1]);
                    unsigned int got_64 = __shfl_xor_sync(0xFFFFFFFF, sent_64, 1);
                    unsigned int kept_lo_64 = ((flag_32 != 0) ? got_64 : words[0]);
                    unsigned int kept_hi_64 = ((flag_32 != 0) ? words[1] : got_64);
                    words[0] = kept_lo_64;
                    words[1] = kept_hi_64;
                    unsigned int sent_65 = ((flag_32 != 0) ? words[2] : words[3]);
                    unsigned int got_65 = __shfl_xor_sync(0xFFFFFFFF, sent_65, 1);
                    unsigned int kept_lo_65 = ((flag_32 != 0) ? got_65 : words[2]);
                    unsigned int kept_hi_65 = ((flag_32 != 0) ? words[3] : got_65);
                    words[2] = kept_lo_65;
                    words[3] = kept_hi_65;
                    unsigned int flag_33 = lane >> 1 & 1;
                    unsigned int sent_66 = ((flag_33 != 0) ? words[0] : words[2]);
                    unsigned int got_66 = __shfl_xor_sync(0xFFFFFFFF, sent_66, 2);
                    unsigned int kept_lo_66 = ((flag_33 != 0) ? got_66 : words[0]);
                    unsigned int kept_hi_66 = ((flag_33 != 0) ? words[2] : got_66);
                    words[0] = kept_lo_66;
                    words[2] = kept_hi_66;
                    unsigned int sent_67 = ((flag_33 != 0) ? words[1] : words[3]);
                    unsigned int got_67 = __shfl_xor_sync(0xFFFFFFFF, sent_67, 2);
                    unsigned int kept_lo_67 = ((flag_33 != 0) ? got_67 : words[1]);
                    unsigned int kept_hi_67 = ((flag_33 != 0) ? words[3] : got_67);
                    words[1] = kept_lo_67;
                    words[3] = kept_hi_67;
                    if (row0_1 < limit) {
                        reinterpret_cast<int4*>(y1 + (row0_1 * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_34 = lane & 1;
                    unsigned int sent_68 = ((flag_34 != 0) ? words[4] : words[5]);
                    unsigned int got_68 = __shfl_xor_sync(0xFFFFFFFF, sent_68, 1);
                    unsigned int kept_lo_68 = ((flag_34 != 0) ? got_68 : words[4]);
                    unsigned int kept_hi_68 = ((flag_34 != 0) ? words[5] : got_68);
                    words[4] = kept_lo_68;
                    words[5] = kept_hi_68;
                    unsigned int sent_69 = ((flag_34 != 0) ? words[6] : words[7]);
                    unsigned int got_69 = __shfl_xor_sync(0xFFFFFFFF, sent_69, 1);
                    unsigned int kept_lo_69 = ((flag_34 != 0) ? got_69 : words[6]);
                    unsigned int kept_hi_69 = ((flag_34 != 0) ? words[7] : got_69);
                    words[6] = kept_lo_69;
                    words[7] = kept_hi_69;
                    unsigned int flag_35 = lane >> 1 & 1;
                    unsigned int sent_70 = ((flag_35 != 0) ? words[4] : words[6]);
                    unsigned int got_70 = __shfl_xor_sync(0xFFFFFFFF, sent_70, 2);
                    unsigned int kept_lo_70 = ((flag_35 != 0) ? got_70 : words[4]);
                    unsigned int kept_hi_70 = ((flag_35 != 0) ? words[6] : got_70);
                    words[4] = kept_lo_70;
                    words[6] = kept_hi_70;
                    unsigned int sent_71 = ((flag_35 != 0) ? words[5] : words[7]);
                    unsigned int got_71 = __shfl_xor_sync(0xFFFFFFFF, sent_71, 2);
                    unsigned int kept_lo_71 = ((flag_35 != 0) ? got_71 : words[5]);
                    unsigned int kept_hi_71 = ((flag_35 != 0) ? words[7] : got_71);
                    words[5] = kept_lo_71;
                    words[7] = kept_hi_71;
                    if (row0_1 < limit) {
                        reinterpret_cast<int4*>(y1 + (row0_1 * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_96;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_96) : "f"(accum[3] * scale), "f"(accum[2] * scale));
                    words[0] = _cvt_rn_f16x2_f32_96;
                    uint32_t _cvt_rn_f16x2_f32_97;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_97) : "f"(accum[7] * scale), "f"(accum[6] * scale));
                    words[1] = _cvt_rn_f16x2_f32_97;
                    uint32_t _cvt_rn_f16x2_f32_98;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_98) : "f"(accum[11] * scale), "f"(accum[10] * scale));
                    words[2] = _cvt_rn_f16x2_f32_98;
                    uint32_t _cvt_rn_f16x2_f32_99;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_99) : "f"(accum[15] * scale), "f"(accum[14] * scale));
                    words[3] = _cvt_rn_f16x2_f32_99;
                    uint32_t _cvt_rn_f16x2_f32_100;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_100) : "f"(accum[19] * scale), "f"(accum[18] * scale));
                    words[4] = _cvt_rn_f16x2_f32_100;
                    uint32_t _cvt_rn_f16x2_f32_101;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_101) : "f"(accum[23] * scale), "f"(accum[22] * scale));
                    words[5] = _cvt_rn_f16x2_f32_101;
                    uint32_t _cvt_rn_f16x2_f32_102;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_102) : "f"(accum[27] * scale), "f"(accum[26] * scale));
                    words[6] = _cvt_rn_f16x2_f32_102;
                    uint32_t _cvt_rn_f16x2_f32_103;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_103) : "f"(accum[31] * scale), "f"(accum[30] * scale));
                    words[7] = _cvt_rn_f16x2_f32_103;
                    unsigned int flag_36 = lane & 1;
                    unsigned int sent_72 = ((flag_36 != 0) ? words[0] : words[1]);
                    unsigned int got_72 = __shfl_xor_sync(0xFFFFFFFF, sent_72, 1);
                    unsigned int kept_lo_72 = ((flag_36 != 0) ? got_72 : words[0]);
                    unsigned int kept_hi_72 = ((flag_36 != 0) ? words[1] : got_72);
                    words[0] = kept_lo_72;
                    words[1] = kept_hi_72;
                    unsigned int sent_73 = ((flag_36 != 0) ? words[2] : words[3]);
                    unsigned int got_73 = __shfl_xor_sync(0xFFFFFFFF, sent_73, 1);
                    unsigned int kept_lo_73 = ((flag_36 != 0) ? got_73 : words[2]);
                    unsigned int kept_hi_73 = ((flag_36 != 0) ? words[3] : got_73);
                    words[2] = kept_lo_73;
                    words[3] = kept_hi_73;
                    unsigned int flag_37 = lane >> 1 & 1;
                    unsigned int sent_74 = ((flag_37 != 0) ? words[0] : words[2]);
                    unsigned int got_74 = __shfl_xor_sync(0xFFFFFFFF, sent_74, 2);
                    unsigned int kept_lo_74 = ((flag_37 != 0) ? got_74 : words[0]);
                    unsigned int kept_hi_74 = ((flag_37 != 0) ? words[2] : got_74);
                    words[0] = kept_lo_74;
                    words[2] = kept_hi_74;
                    unsigned int sent_75 = ((flag_37 != 0) ? words[1] : words[3]);
                    unsigned int got_75 = __shfl_xor_sync(0xFFFFFFFF, sent_75, 2);
                    unsigned int kept_lo_75 = ((flag_37 != 0) ? got_75 : words[1]);
                    unsigned int kept_hi_75 = ((flag_37 != 0) ? words[3] : got_75);
                    words[1] = kept_lo_75;
                    words[3] = kept_hi_75;
                    if (row0_1 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 8) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_38 = lane & 1;
                    unsigned int sent_76 = ((flag_38 != 0) ? words[4] : words[5]);
                    unsigned int got_76 = __shfl_xor_sync(0xFFFFFFFF, sent_76, 1);
                    unsigned int kept_lo_76 = ((flag_38 != 0) ? got_76 : words[4]);
                    unsigned int kept_hi_76 = ((flag_38 != 0) ? words[5] : got_76);
                    words[4] = kept_lo_76;
                    words[5] = kept_hi_76;
                    unsigned int sent_77 = ((flag_38 != 0) ? words[6] : words[7]);
                    unsigned int got_77 = __shfl_xor_sync(0xFFFFFFFF, sent_77, 1);
                    unsigned int kept_lo_77 = ((flag_38 != 0) ? got_77 : words[6]);
                    unsigned int kept_hi_77 = ((flag_38 != 0) ? words[7] : got_77);
                    words[6] = kept_lo_77;
                    words[7] = kept_hi_77;
                    unsigned int flag_39 = lane >> 1 & 1;
                    unsigned int sent_78 = ((flag_39 != 0) ? words[4] : words[6]);
                    unsigned int got_78 = __shfl_xor_sync(0xFFFFFFFF, sent_78, 2);
                    unsigned int kept_lo_78 = ((flag_39 != 0) ? got_78 : words[4]);
                    unsigned int kept_hi_78 = ((flag_39 != 0) ? words[6] : got_78);
                    words[4] = kept_lo_78;
                    words[6] = kept_hi_78;
                    unsigned int sent_79 = ((flag_39 != 0) ? words[5] : words[7]);
                    unsigned int got_79 = __shfl_xor_sync(0xFFFFFFFF, sent_79, 2);
                    unsigned int kept_lo_79 = ((flag_39 != 0) ? got_79 : words[5]);
                    unsigned int kept_hi_79 = ((flag_39 != 0) ? words[7] : got_79);
                    words[5] = kept_lo_79;
                    words[7] = kept_hi_79;
                    if (row0_1 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 8) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_104;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_104) : "f"(accum[33] * scale), "f"(accum[32] * scale));
                    words[0] = _cvt_rn_f16x2_f32_104;
                    uint32_t _cvt_rn_f16x2_f32_105;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_105) : "f"(accum[37] * scale), "f"(accum[36] * scale));
                    words[1] = _cvt_rn_f16x2_f32_105;
                    uint32_t _cvt_rn_f16x2_f32_106;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_106) : "f"(accum[41] * scale), "f"(accum[40] * scale));
                    words[2] = _cvt_rn_f16x2_f32_106;
                    uint32_t _cvt_rn_f16x2_f32_107;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_107) : "f"(accum[45] * scale), "f"(accum[44] * scale));
                    words[3] = _cvt_rn_f16x2_f32_107;
                    uint32_t _cvt_rn_f16x2_f32_108;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_108) : "f"(accum[49] * scale), "f"(accum[48] * scale));
                    words[4] = _cvt_rn_f16x2_f32_108;
                    uint32_t _cvt_rn_f16x2_f32_109;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_109) : "f"(accum[53] * scale), "f"(accum[52] * scale));
                    words[5] = _cvt_rn_f16x2_f32_109;
                    uint32_t _cvt_rn_f16x2_f32_110;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_110) : "f"(accum[57] * scale), "f"(accum[56] * scale));
                    words[6] = _cvt_rn_f16x2_f32_110;
                    uint32_t _cvt_rn_f16x2_f32_111;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_111) : "f"(accum[61] * scale), "f"(accum[60] * scale));
                    words[7] = _cvt_rn_f16x2_f32_111;
                    unsigned int flag_40 = lane & 1;
                    unsigned int sent_80 = ((flag_40 != 0) ? words[0] : words[1]);
                    unsigned int got_80 = __shfl_xor_sync(0xFFFFFFFF, sent_80, 1);
                    unsigned int kept_lo_80 = ((flag_40 != 0) ? got_80 : words[0]);
                    unsigned int kept_hi_80 = ((flag_40 != 0) ? words[1] : got_80);
                    words[0] = kept_lo_80;
                    words[1] = kept_hi_80;
                    unsigned int sent_81 = ((flag_40 != 0) ? words[2] : words[3]);
                    unsigned int got_81 = __shfl_xor_sync(0xFFFFFFFF, sent_81, 1);
                    unsigned int kept_lo_81 = ((flag_40 != 0) ? got_81 : words[2]);
                    unsigned int kept_hi_81 = ((flag_40 != 0) ? words[3] : got_81);
                    words[2] = kept_lo_81;
                    words[3] = kept_hi_81;
                    unsigned int flag_41 = lane >> 1 & 1;
                    unsigned int sent_82 = ((flag_41 != 0) ? words[0] : words[2]);
                    unsigned int got_82 = __shfl_xor_sync(0xFFFFFFFF, sent_82, 2);
                    unsigned int kept_lo_82 = ((flag_41 != 0) ? got_82 : words[0]);
                    unsigned int kept_hi_82 = ((flag_41 != 0) ? words[2] : got_82);
                    words[0] = kept_lo_82;
                    words[2] = kept_hi_82;
                    unsigned int sent_83 = ((flag_41 != 0) ? words[1] : words[3]);
                    unsigned int got_83 = __shfl_xor_sync(0xFFFFFFFF, sent_83, 2);
                    unsigned int kept_lo_83 = ((flag_41 != 0) ? got_83 : words[1]);
                    unsigned int kept_hi_83 = ((flag_41 != 0) ? words[3] : got_83);
                    words[1] = kept_lo_83;
                    words[3] = kept_hi_83;
                    if (row0_1 + 16 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 16) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_42 = lane & 1;
                    unsigned int sent_84 = ((flag_42 != 0) ? words[4] : words[5]);
                    unsigned int got_84 = __shfl_xor_sync(0xFFFFFFFF, sent_84, 1);
                    unsigned int kept_lo_84 = ((flag_42 != 0) ? got_84 : words[4]);
                    unsigned int kept_hi_84 = ((flag_42 != 0) ? words[5] : got_84);
                    words[4] = kept_lo_84;
                    words[5] = kept_hi_84;
                    unsigned int sent_85 = ((flag_42 != 0) ? words[6] : words[7]);
                    unsigned int got_85 = __shfl_xor_sync(0xFFFFFFFF, sent_85, 1);
                    unsigned int kept_lo_85 = ((flag_42 != 0) ? got_85 : words[6]);
                    unsigned int kept_hi_85 = ((flag_42 != 0) ? words[7] : got_85);
                    words[6] = kept_lo_85;
                    words[7] = kept_hi_85;
                    unsigned int flag_43 = lane >> 1 & 1;
                    unsigned int sent_86 = ((flag_43 != 0) ? words[4] : words[6]);
                    unsigned int got_86 = __shfl_xor_sync(0xFFFFFFFF, sent_86, 2);
                    unsigned int kept_lo_86 = ((flag_43 != 0) ? got_86 : words[4]);
                    unsigned int kept_hi_86 = ((flag_43 != 0) ? words[6] : got_86);
                    words[4] = kept_lo_86;
                    words[6] = kept_hi_86;
                    unsigned int sent_87 = ((flag_43 != 0) ? words[5] : words[7]);
                    unsigned int got_87 = __shfl_xor_sync(0xFFFFFFFF, sent_87, 2);
                    unsigned int kept_lo_87 = ((flag_43 != 0) ? got_87 : words[5]);
                    unsigned int kept_hi_87 = ((flag_43 != 0) ? words[7] : got_87);
                    words[5] = kept_lo_87;
                    words[7] = kept_hi_87;
                    if (row0_1 + 16 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 16) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_112;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_112) : "f"(accum[35] * scale), "f"(accum[34] * scale));
                    words[0] = _cvt_rn_f16x2_f32_112;
                    uint32_t _cvt_rn_f16x2_f32_113;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_113) : "f"(accum[39] * scale), "f"(accum[38] * scale));
                    words[1] = _cvt_rn_f16x2_f32_113;
                    uint32_t _cvt_rn_f16x2_f32_114;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_114) : "f"(accum[43] * scale), "f"(accum[42] * scale));
                    words[2] = _cvt_rn_f16x2_f32_114;
                    uint32_t _cvt_rn_f16x2_f32_115;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_115) : "f"(accum[47] * scale), "f"(accum[46] * scale));
                    words[3] = _cvt_rn_f16x2_f32_115;
                    uint32_t _cvt_rn_f16x2_f32_116;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_116) : "f"(accum[51] * scale), "f"(accum[50] * scale));
                    words[4] = _cvt_rn_f16x2_f32_116;
                    uint32_t _cvt_rn_f16x2_f32_117;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_117) : "f"(accum[55] * scale), "f"(accum[54] * scale));
                    words[5] = _cvt_rn_f16x2_f32_117;
                    uint32_t _cvt_rn_f16x2_f32_118;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_118) : "f"(accum[59] * scale), "f"(accum[58] * scale));
                    words[6] = _cvt_rn_f16x2_f32_118;
                    uint32_t _cvt_rn_f16x2_f32_119;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_119) : "f"(accum[63] * scale), "f"(accum[62] * scale));
                    words[7] = _cvt_rn_f16x2_f32_119;
                    unsigned int flag_44 = lane & 1;
                    unsigned int sent_88 = ((flag_44 != 0) ? words[0] : words[1]);
                    unsigned int got_88 = __shfl_xor_sync(0xFFFFFFFF, sent_88, 1);
                    unsigned int kept_lo_88 = ((flag_44 != 0) ? got_88 : words[0]);
                    unsigned int kept_hi_88 = ((flag_44 != 0) ? words[1] : got_88);
                    words[0] = kept_lo_88;
                    words[1] = kept_hi_88;
                    unsigned int sent_89 = ((flag_44 != 0) ? words[2] : words[3]);
                    unsigned int got_89 = __shfl_xor_sync(0xFFFFFFFF, sent_89, 1);
                    unsigned int kept_lo_89 = ((flag_44 != 0) ? got_89 : words[2]);
                    unsigned int kept_hi_89 = ((flag_44 != 0) ? words[3] : got_89);
                    words[2] = kept_lo_89;
                    words[3] = kept_hi_89;
                    unsigned int flag_45 = lane >> 1 & 1;
                    unsigned int sent_90 = ((flag_45 != 0) ? words[0] : words[2]);
                    unsigned int got_90 = __shfl_xor_sync(0xFFFFFFFF, sent_90, 2);
                    unsigned int kept_lo_90 = ((flag_45 != 0) ? got_90 : words[0]);
                    unsigned int kept_hi_90 = ((flag_45 != 0) ? words[2] : got_90);
                    words[0] = kept_lo_90;
                    words[2] = kept_hi_90;
                    unsigned int sent_91 = ((flag_45 != 0) ? words[1] : words[3]);
                    unsigned int got_91 = __shfl_xor_sync(0xFFFFFFFF, sent_91, 2);
                    unsigned int kept_lo_91 = ((flag_45 != 0) ? got_91 : words[1]);
                    unsigned int kept_hi_91 = ((flag_45 != 0) ? words[3] : got_91);
                    words[1] = kept_lo_91;
                    words[3] = kept_hi_91;
                    if (row0_1 + 16 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 16 + 8) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_46 = lane & 1;
                    unsigned int sent_92 = ((flag_46 != 0) ? words[4] : words[5]);
                    unsigned int got_92 = __shfl_xor_sync(0xFFFFFFFF, sent_92, 1);
                    unsigned int kept_lo_92 = ((flag_46 != 0) ? got_92 : words[4]);
                    unsigned int kept_hi_92 = ((flag_46 != 0) ? words[5] : got_92);
                    words[4] = kept_lo_92;
                    words[5] = kept_hi_92;
                    unsigned int sent_93 = ((flag_46 != 0) ? words[6] : words[7]);
                    unsigned int got_93 = __shfl_xor_sync(0xFFFFFFFF, sent_93, 1);
                    unsigned int kept_lo_93 = ((flag_46 != 0) ? got_93 : words[6]);
                    unsigned int kept_hi_93 = ((flag_46 != 0) ? words[7] : got_93);
                    words[6] = kept_lo_93;
                    words[7] = kept_hi_93;
                    unsigned int flag_47 = lane >> 1 & 1;
                    unsigned int sent_94 = ((flag_47 != 0) ? words[4] : words[6]);
                    unsigned int got_94 = __shfl_xor_sync(0xFFFFFFFF, sent_94, 2);
                    unsigned int kept_lo_94 = ((flag_47 != 0) ? got_94 : words[4]);
                    unsigned int kept_hi_94 = ((flag_47 != 0) ? words[6] : got_94);
                    words[4] = kept_lo_94;
                    words[6] = kept_hi_94;
                    unsigned int sent_95 = ((flag_47 != 0) ? words[5] : words[7]);
                    unsigned int got_95 = __shfl_xor_sync(0xFFFFFFFF, sent_95, 2);
                    unsigned int kept_lo_95 = ((flag_47 != 0) ? got_95 : words[5]);
                    unsigned int kept_hi_95 = ((flag_47 != 0) ? words[7] : got_95);
                    words[5] = kept_lo_95;
                    words[7] = kept_hi_95;
                    if (row0_1 + 16 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 16 + 8) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_120;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_120) : "f"(accum[65] * scale), "f"(accum[64] * scale));
                    words[0] = _cvt_rn_f16x2_f32_120;
                    uint32_t _cvt_rn_f16x2_f32_121;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_121) : "f"(accum[69] * scale), "f"(accum[68] * scale));
                    words[1] = _cvt_rn_f16x2_f32_121;
                    uint32_t _cvt_rn_f16x2_f32_122;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_122) : "f"(accum[73] * scale), "f"(accum[72] * scale));
                    words[2] = _cvt_rn_f16x2_f32_122;
                    uint32_t _cvt_rn_f16x2_f32_123;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_123) : "f"(accum[77] * scale), "f"(accum[76] * scale));
                    words[3] = _cvt_rn_f16x2_f32_123;
                    uint32_t _cvt_rn_f16x2_f32_124;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_124) : "f"(accum[81] * scale), "f"(accum[80] * scale));
                    words[4] = _cvt_rn_f16x2_f32_124;
                    uint32_t _cvt_rn_f16x2_f32_125;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_125) : "f"(accum[85] * scale), "f"(accum[84] * scale));
                    words[5] = _cvt_rn_f16x2_f32_125;
                    uint32_t _cvt_rn_f16x2_f32_126;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_126) : "f"(accum[89] * scale), "f"(accum[88] * scale));
                    words[6] = _cvt_rn_f16x2_f32_126;
                    uint32_t _cvt_rn_f16x2_f32_127;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_127) : "f"(accum[93] * scale), "f"(accum[92] * scale));
                    words[7] = _cvt_rn_f16x2_f32_127;
                    unsigned int flag_48 = lane & 1;
                    unsigned int sent_96 = ((flag_48 != 0) ? words[0] : words[1]);
                    unsigned int got_96 = __shfl_xor_sync(0xFFFFFFFF, sent_96, 1);
                    unsigned int kept_lo_96 = ((flag_48 != 0) ? got_96 : words[0]);
                    unsigned int kept_hi_96 = ((flag_48 != 0) ? words[1] : got_96);
                    words[0] = kept_lo_96;
                    words[1] = kept_hi_96;
                    unsigned int sent_97 = ((flag_48 != 0) ? words[2] : words[3]);
                    unsigned int got_97 = __shfl_xor_sync(0xFFFFFFFF, sent_97, 1);
                    unsigned int kept_lo_97 = ((flag_48 != 0) ? got_97 : words[2]);
                    unsigned int kept_hi_97 = ((flag_48 != 0) ? words[3] : got_97);
                    words[2] = kept_lo_97;
                    words[3] = kept_hi_97;
                    unsigned int flag_49 = lane >> 1 & 1;
                    unsigned int sent_98 = ((flag_49 != 0) ? words[0] : words[2]);
                    unsigned int got_98 = __shfl_xor_sync(0xFFFFFFFF, sent_98, 2);
                    unsigned int kept_lo_98 = ((flag_49 != 0) ? got_98 : words[0]);
                    unsigned int kept_hi_98 = ((flag_49 != 0) ? words[2] : got_98);
                    words[0] = kept_lo_98;
                    words[2] = kept_hi_98;
                    unsigned int sent_99 = ((flag_49 != 0) ? words[1] : words[3]);
                    unsigned int got_99 = __shfl_xor_sync(0xFFFFFFFF, sent_99, 2);
                    unsigned int kept_lo_99 = ((flag_49 != 0) ? got_99 : words[1]);
                    unsigned int kept_hi_99 = ((flag_49 != 0) ? words[3] : got_99);
                    words[1] = kept_lo_99;
                    words[3] = kept_hi_99;
                    if (row0_1 + 32 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 32) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_50 = lane & 1;
                    unsigned int sent_100 = ((flag_50 != 0) ? words[4] : words[5]);
                    unsigned int got_100 = __shfl_xor_sync(0xFFFFFFFF, sent_100, 1);
                    unsigned int kept_lo_100 = ((flag_50 != 0) ? got_100 : words[4]);
                    unsigned int kept_hi_100 = ((flag_50 != 0) ? words[5] : got_100);
                    words[4] = kept_lo_100;
                    words[5] = kept_hi_100;
                    unsigned int sent_101 = ((flag_50 != 0) ? words[6] : words[7]);
                    unsigned int got_101 = __shfl_xor_sync(0xFFFFFFFF, sent_101, 1);
                    unsigned int kept_lo_101 = ((flag_50 != 0) ? got_101 : words[6]);
                    unsigned int kept_hi_101 = ((flag_50 != 0) ? words[7] : got_101);
                    words[6] = kept_lo_101;
                    words[7] = kept_hi_101;
                    unsigned int flag_51 = lane >> 1 & 1;
                    unsigned int sent_102 = ((flag_51 != 0) ? words[4] : words[6]);
                    unsigned int got_102 = __shfl_xor_sync(0xFFFFFFFF, sent_102, 2);
                    unsigned int kept_lo_102 = ((flag_51 != 0) ? got_102 : words[4]);
                    unsigned int kept_hi_102 = ((flag_51 != 0) ? words[6] : got_102);
                    words[4] = kept_lo_102;
                    words[6] = kept_hi_102;
                    unsigned int sent_103 = ((flag_51 != 0) ? words[5] : words[7]);
                    unsigned int got_103 = __shfl_xor_sync(0xFFFFFFFF, sent_103, 2);
                    unsigned int kept_lo_103 = ((flag_51 != 0) ? got_103 : words[5]);
                    unsigned int kept_hi_103 = ((flag_51 != 0) ? words[7] : got_103);
                    words[5] = kept_lo_103;
                    words[7] = kept_hi_103;
                    if (row0_1 + 32 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 32) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_128;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_128) : "f"(accum[67] * scale), "f"(accum[66] * scale));
                    words[0] = _cvt_rn_f16x2_f32_128;
                    uint32_t _cvt_rn_f16x2_f32_129;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_129) : "f"(accum[71] * scale), "f"(accum[70] * scale));
                    words[1] = _cvt_rn_f16x2_f32_129;
                    uint32_t _cvt_rn_f16x2_f32_130;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_130) : "f"(accum[75] * scale), "f"(accum[74] * scale));
                    words[2] = _cvt_rn_f16x2_f32_130;
                    uint32_t _cvt_rn_f16x2_f32_131;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_131) : "f"(accum[79] * scale), "f"(accum[78] * scale));
                    words[3] = _cvt_rn_f16x2_f32_131;
                    uint32_t _cvt_rn_f16x2_f32_132;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_132) : "f"(accum[83] * scale), "f"(accum[82] * scale));
                    words[4] = _cvt_rn_f16x2_f32_132;
                    uint32_t _cvt_rn_f16x2_f32_133;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_133) : "f"(accum[87] * scale), "f"(accum[86] * scale));
                    words[5] = _cvt_rn_f16x2_f32_133;
                    uint32_t _cvt_rn_f16x2_f32_134;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_134) : "f"(accum[91] * scale), "f"(accum[90] * scale));
                    words[6] = _cvt_rn_f16x2_f32_134;
                    uint32_t _cvt_rn_f16x2_f32_135;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_135) : "f"(accum[95] * scale), "f"(accum[94] * scale));
                    words[7] = _cvt_rn_f16x2_f32_135;
                    unsigned int flag_52 = lane & 1;
                    unsigned int sent_104 = ((flag_52 != 0) ? words[0] : words[1]);
                    unsigned int got_104 = __shfl_xor_sync(0xFFFFFFFF, sent_104, 1);
                    unsigned int kept_lo_104 = ((flag_52 != 0) ? got_104 : words[0]);
                    unsigned int kept_hi_104 = ((flag_52 != 0) ? words[1] : got_104);
                    words[0] = kept_lo_104;
                    words[1] = kept_hi_104;
                    unsigned int sent_105 = ((flag_52 != 0) ? words[2] : words[3]);
                    unsigned int got_105 = __shfl_xor_sync(0xFFFFFFFF, sent_105, 1);
                    unsigned int kept_lo_105 = ((flag_52 != 0) ? got_105 : words[2]);
                    unsigned int kept_hi_105 = ((flag_52 != 0) ? words[3] : got_105);
                    words[2] = kept_lo_105;
                    words[3] = kept_hi_105;
                    unsigned int flag_53 = lane >> 1 & 1;
                    unsigned int sent_106 = ((flag_53 != 0) ? words[0] : words[2]);
                    unsigned int got_106 = __shfl_xor_sync(0xFFFFFFFF, sent_106, 2);
                    unsigned int kept_lo_106 = ((flag_53 != 0) ? got_106 : words[0]);
                    unsigned int kept_hi_106 = ((flag_53 != 0) ? words[2] : got_106);
                    words[0] = kept_lo_106;
                    words[2] = kept_hi_106;
                    unsigned int sent_107 = ((flag_53 != 0) ? words[1] : words[3]);
                    unsigned int got_107 = __shfl_xor_sync(0xFFFFFFFF, sent_107, 2);
                    unsigned int kept_lo_107 = ((flag_53 != 0) ? got_107 : words[1]);
                    unsigned int kept_hi_107 = ((flag_53 != 0) ? words[3] : got_107);
                    words[1] = kept_lo_107;
                    words[3] = kept_hi_107;
                    if (row0_1 + 32 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 32 + 8) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_54 = lane & 1;
                    unsigned int sent_108 = ((flag_54 != 0) ? words[4] : words[5]);
                    unsigned int got_108 = __shfl_xor_sync(0xFFFFFFFF, sent_108, 1);
                    unsigned int kept_lo_108 = ((flag_54 != 0) ? got_108 : words[4]);
                    unsigned int kept_hi_108 = ((flag_54 != 0) ? words[5] : got_108);
                    words[4] = kept_lo_108;
                    words[5] = kept_hi_108;
                    unsigned int sent_109 = ((flag_54 != 0) ? words[6] : words[7]);
                    unsigned int got_109 = __shfl_xor_sync(0xFFFFFFFF, sent_109, 1);
                    unsigned int kept_lo_109 = ((flag_54 != 0) ? got_109 : words[6]);
                    unsigned int kept_hi_109 = ((flag_54 != 0) ? words[7] : got_109);
                    words[6] = kept_lo_109;
                    words[7] = kept_hi_109;
                    unsigned int flag_55 = lane >> 1 & 1;
                    unsigned int sent_110 = ((flag_55 != 0) ? words[4] : words[6]);
                    unsigned int got_110 = __shfl_xor_sync(0xFFFFFFFF, sent_110, 2);
                    unsigned int kept_lo_110 = ((flag_55 != 0) ? got_110 : words[4]);
                    unsigned int kept_hi_110 = ((flag_55 != 0) ? words[6] : got_110);
                    words[4] = kept_lo_110;
                    words[6] = kept_hi_110;
                    unsigned int sent_111 = ((flag_55 != 0) ? words[5] : words[7]);
                    unsigned int got_111 = __shfl_xor_sync(0xFFFFFFFF, sent_111, 2);
                    unsigned int kept_lo_111 = ((flag_55 != 0) ? got_111 : words[5]);
                    unsigned int kept_hi_111 = ((flag_55 != 0) ? words[7] : got_111);
                    words[5] = kept_lo_111;
                    words[7] = kept_hi_111;
                    if (row0_1 + 32 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 32 + 8) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_136;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_136) : "f"(accum[97] * scale), "f"(accum[96] * scale));
                    words[0] = _cvt_rn_f16x2_f32_136;
                    uint32_t _cvt_rn_f16x2_f32_137;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_137) : "f"(accum[101] * scale), "f"(accum[100] * scale));
                    words[1] = _cvt_rn_f16x2_f32_137;
                    uint32_t _cvt_rn_f16x2_f32_138;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_138) : "f"(accum[105] * scale), "f"(accum[104] * scale));
                    words[2] = _cvt_rn_f16x2_f32_138;
                    uint32_t _cvt_rn_f16x2_f32_139;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_139) : "f"(accum[109] * scale), "f"(accum[108] * scale));
                    words[3] = _cvt_rn_f16x2_f32_139;
                    uint32_t _cvt_rn_f16x2_f32_140;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_140) : "f"(accum[113] * scale), "f"(accum[112] * scale));
                    words[4] = _cvt_rn_f16x2_f32_140;
                    uint32_t _cvt_rn_f16x2_f32_141;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_141) : "f"(accum[117] * scale), "f"(accum[116] * scale));
                    words[5] = _cvt_rn_f16x2_f32_141;
                    uint32_t _cvt_rn_f16x2_f32_142;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_142) : "f"(accum[121] * scale), "f"(accum[120] * scale));
                    words[6] = _cvt_rn_f16x2_f32_142;
                    uint32_t _cvt_rn_f16x2_f32_143;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_143) : "f"(accum[125] * scale), "f"(accum[124] * scale));
                    words[7] = _cvt_rn_f16x2_f32_143;
                    unsigned int flag_56 = lane & 1;
                    unsigned int sent_112 = ((flag_56 != 0) ? words[0] : words[1]);
                    unsigned int got_112 = __shfl_xor_sync(0xFFFFFFFF, sent_112, 1);
                    unsigned int kept_lo_112 = ((flag_56 != 0) ? got_112 : words[0]);
                    unsigned int kept_hi_112 = ((flag_56 != 0) ? words[1] : got_112);
                    words[0] = kept_lo_112;
                    words[1] = kept_hi_112;
                    unsigned int sent_113 = ((flag_56 != 0) ? words[2] : words[3]);
                    unsigned int got_113 = __shfl_xor_sync(0xFFFFFFFF, sent_113, 1);
                    unsigned int kept_lo_113 = ((flag_56 != 0) ? got_113 : words[2]);
                    unsigned int kept_hi_113 = ((flag_56 != 0) ? words[3] : got_113);
                    words[2] = kept_lo_113;
                    words[3] = kept_hi_113;
                    unsigned int flag_57 = lane >> 1 & 1;
                    unsigned int sent_114 = ((flag_57 != 0) ? words[0] : words[2]);
                    unsigned int got_114 = __shfl_xor_sync(0xFFFFFFFF, sent_114, 2);
                    unsigned int kept_lo_114 = ((flag_57 != 0) ? got_114 : words[0]);
                    unsigned int kept_hi_114 = ((flag_57 != 0) ? words[2] : got_114);
                    words[0] = kept_lo_114;
                    words[2] = kept_hi_114;
                    unsigned int sent_115 = ((flag_57 != 0) ? words[1] : words[3]);
                    unsigned int got_115 = __shfl_xor_sync(0xFFFFFFFF, sent_115, 2);
                    unsigned int kept_lo_115 = ((flag_57 != 0) ? got_115 : words[1]);
                    unsigned int kept_hi_115 = ((flag_57 != 0) ? words[3] : got_115);
                    words[1] = kept_lo_115;
                    words[3] = kept_hi_115;
                    if (row0_1 + 48 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 48) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_58 = lane & 1;
                    unsigned int sent_116 = ((flag_58 != 0) ? words[4] : words[5]);
                    unsigned int got_116 = __shfl_xor_sync(0xFFFFFFFF, sent_116, 1);
                    unsigned int kept_lo_116 = ((flag_58 != 0) ? got_116 : words[4]);
                    unsigned int kept_hi_116 = ((flag_58 != 0) ? words[5] : got_116);
                    words[4] = kept_lo_116;
                    words[5] = kept_hi_116;
                    unsigned int sent_117 = ((flag_58 != 0) ? words[6] : words[7]);
                    unsigned int got_117 = __shfl_xor_sync(0xFFFFFFFF, sent_117, 1);
                    unsigned int kept_lo_117 = ((flag_58 != 0) ? got_117 : words[6]);
                    unsigned int kept_hi_117 = ((flag_58 != 0) ? words[7] : got_117);
                    words[6] = kept_lo_117;
                    words[7] = kept_hi_117;
                    unsigned int flag_59 = lane >> 1 & 1;
                    unsigned int sent_118 = ((flag_59 != 0) ? words[4] : words[6]);
                    unsigned int got_118 = __shfl_xor_sync(0xFFFFFFFF, sent_118, 2);
                    unsigned int kept_lo_118 = ((flag_59 != 0) ? got_118 : words[4]);
                    unsigned int kept_hi_118 = ((flag_59 != 0) ? words[6] : got_118);
                    words[4] = kept_lo_118;
                    words[6] = kept_hi_118;
                    unsigned int sent_119 = ((flag_59 != 0) ? words[5] : words[7]);
                    unsigned int got_119 = __shfl_xor_sync(0xFFFFFFFF, sent_119, 2);
                    unsigned int kept_lo_119 = ((flag_59 != 0) ? got_119 : words[5]);
                    unsigned int kept_hi_119 = ((flag_59 != 0) ? words[7] : got_119);
                    words[5] = kept_lo_119;
                    words[7] = kept_hi_119;
                    if (row0_1 + 48 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 48) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_144;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_144) : "f"(accum[99] * scale), "f"(accum[98] * scale));
                    words[0] = _cvt_rn_f16x2_f32_144;
                    uint32_t _cvt_rn_f16x2_f32_145;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_145) : "f"(accum[103] * scale), "f"(accum[102] * scale));
                    words[1] = _cvt_rn_f16x2_f32_145;
                    uint32_t _cvt_rn_f16x2_f32_146;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_146) : "f"(accum[107] * scale), "f"(accum[106] * scale));
                    words[2] = _cvt_rn_f16x2_f32_146;
                    uint32_t _cvt_rn_f16x2_f32_147;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_147) : "f"(accum[111] * scale), "f"(accum[110] * scale));
                    words[3] = _cvt_rn_f16x2_f32_147;
                    uint32_t _cvt_rn_f16x2_f32_148;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_148) : "f"(accum[115] * scale), "f"(accum[114] * scale));
                    words[4] = _cvt_rn_f16x2_f32_148;
                    uint32_t _cvt_rn_f16x2_f32_149;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_149) : "f"(accum[119] * scale), "f"(accum[118] * scale));
                    words[5] = _cvt_rn_f16x2_f32_149;
                    uint32_t _cvt_rn_f16x2_f32_150;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_150) : "f"(accum[123] * scale), "f"(accum[122] * scale));
                    words[6] = _cvt_rn_f16x2_f32_150;
                    uint32_t _cvt_rn_f16x2_f32_151;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_151) : "f"(accum[127] * scale), "f"(accum[126] * scale));
                    words[7] = _cvt_rn_f16x2_f32_151;
                    unsigned int flag_60 = lane & 1;
                    unsigned int sent_120 = ((flag_60 != 0) ? words[0] : words[1]);
                    unsigned int got_120 = __shfl_xor_sync(0xFFFFFFFF, sent_120, 1);
                    unsigned int kept_lo_120 = ((flag_60 != 0) ? got_120 : words[0]);
                    unsigned int kept_hi_120 = ((flag_60 != 0) ? words[1] : got_120);
                    words[0] = kept_lo_120;
                    words[1] = kept_hi_120;
                    unsigned int sent_121 = ((flag_60 != 0) ? words[2] : words[3]);
                    unsigned int got_121 = __shfl_xor_sync(0xFFFFFFFF, sent_121, 1);
                    unsigned int kept_lo_121 = ((flag_60 != 0) ? got_121 : words[2]);
                    unsigned int kept_hi_121 = ((flag_60 != 0) ? words[3] : got_121);
                    words[2] = kept_lo_121;
                    words[3] = kept_hi_121;
                    unsigned int flag_61 = lane >> 1 & 1;
                    unsigned int sent_122 = ((flag_61 != 0) ? words[0] : words[2]);
                    unsigned int got_122 = __shfl_xor_sync(0xFFFFFFFF, sent_122, 2);
                    unsigned int kept_lo_122 = ((flag_61 != 0) ? got_122 : words[0]);
                    unsigned int kept_hi_122 = ((flag_61 != 0) ? words[2] : got_122);
                    words[0] = kept_lo_122;
                    words[2] = kept_hi_122;
                    unsigned int sent_123 = ((flag_61 != 0) ? words[1] : words[3]);
                    unsigned int got_123 = __shfl_xor_sync(0xFFFFFFFF, sent_123, 2);
                    unsigned int kept_lo_123 = ((flag_61 != 0) ? got_123 : words[1]);
                    unsigned int kept_hi_123 = ((flag_61 != 0) ? words[3] : got_123);
                    words[1] = kept_lo_123;
                    words[3] = kept_hi_123;
                    if (row0_1 + 48 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 48 + 8) * 1024 + col0_1) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_62 = lane & 1;
                    unsigned int sent_124 = ((flag_62 != 0) ? words[4] : words[5]);
                    unsigned int got_124 = __shfl_xor_sync(0xFFFFFFFF, sent_124, 1);
                    unsigned int kept_lo_124 = ((flag_62 != 0) ? got_124 : words[4]);
                    unsigned int kept_hi_124 = ((flag_62 != 0) ? words[5] : got_124);
                    words[4] = kept_lo_124;
                    words[5] = kept_hi_124;
                    unsigned int sent_125 = ((flag_62 != 0) ? words[6] : words[7]);
                    unsigned int got_125 = __shfl_xor_sync(0xFFFFFFFF, sent_125, 1);
                    unsigned int kept_lo_125 = ((flag_62 != 0) ? got_125 : words[6]);
                    unsigned int kept_hi_125 = ((flag_62 != 0) ? words[7] : got_125);
                    words[6] = kept_lo_125;
                    words[7] = kept_hi_125;
                    unsigned int flag_63 = lane >> 1 & 1;
                    unsigned int sent_126 = ((flag_63 != 0) ? words[4] : words[6]);
                    unsigned int got_126 = __shfl_xor_sync(0xFFFFFFFF, sent_126, 2);
                    unsigned int kept_lo_126 = ((flag_63 != 0) ? got_126 : words[4]);
                    unsigned int kept_hi_126 = ((flag_63 != 0) ? words[6] : got_126);
                    words[4] = kept_lo_126;
                    words[6] = kept_hi_126;
                    unsigned int sent_127 = ((flag_63 != 0) ? words[5] : words[7]);
                    unsigned int got_127 = __shfl_xor_sync(0xFFFFFFFF, sent_127, 2);
                    unsigned int kept_lo_127 = ((flag_63 != 0) ? got_127 : words[5]);
                    unsigned int kept_hi_127 = ((flag_63 != 0) ? words[7] : got_127);
                    words[5] = kept_lo_127;
                    words[7] = kept_hi_127;
                    if (row0_1 + 48 + 8 < limit) {
                        reinterpret_cast<int4*>(y1 + ((row0_1 + 48 + 8) * 1024 + col0_1 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                } else {
                    int row0_2 = tile_m_1 * 256 + warp_m * 64 + (lane >> 2);
                    int col0_2 = n_tile * 128 + warp_n * 64 + (lane & 3) * 8;
                    uint32_t _cvt_rn_f16x2_f32_152;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_152) : "f"(accum[1] * scale), "f"(accum[0] * scale));
                    words[0] = _cvt_rn_f16x2_f32_152;
                    uint32_t _cvt_rn_f16x2_f32_153;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_153) : "f"(accum[5] * scale), "f"(accum[4] * scale));
                    words[1] = _cvt_rn_f16x2_f32_153;
                    uint32_t _cvt_rn_f16x2_f32_154;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_154) : "f"(accum[9] * scale), "f"(accum[8] * scale));
                    words[2] = _cvt_rn_f16x2_f32_154;
                    uint32_t _cvt_rn_f16x2_f32_155;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_155) : "f"(accum[13] * scale), "f"(accum[12] * scale));
                    words[3] = _cvt_rn_f16x2_f32_155;
                    uint32_t _cvt_rn_f16x2_f32_156;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_156) : "f"(accum[17] * scale), "f"(accum[16] * scale));
                    words[4] = _cvt_rn_f16x2_f32_156;
                    uint32_t _cvt_rn_f16x2_f32_157;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_157) : "f"(accum[21] * scale), "f"(accum[20] * scale));
                    words[5] = _cvt_rn_f16x2_f32_157;
                    uint32_t _cvt_rn_f16x2_f32_158;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_158) : "f"(accum[25] * scale), "f"(accum[24] * scale));
                    words[6] = _cvt_rn_f16x2_f32_158;
                    uint32_t _cvt_rn_f16x2_f32_159;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_159) : "f"(accum[29] * scale), "f"(accum[28] * scale));
                    words[7] = _cvt_rn_f16x2_f32_159;
                    unsigned int flag_64 = lane & 1;
                    unsigned int sent_128 = ((flag_64 != 0) ? words[0] : words[1]);
                    unsigned int got_128 = __shfl_xor_sync(0xFFFFFFFF, sent_128, 1);
                    unsigned int kept_lo_128 = ((flag_64 != 0) ? got_128 : words[0]);
                    unsigned int kept_hi_128 = ((flag_64 != 0) ? words[1] : got_128);
                    words[0] = kept_lo_128;
                    words[1] = kept_hi_128;
                    unsigned int sent_129 = ((flag_64 != 0) ? words[2] : words[3]);
                    unsigned int got_129 = __shfl_xor_sync(0xFFFFFFFF, sent_129, 1);
                    unsigned int kept_lo_129 = ((flag_64 != 0) ? got_129 : words[2]);
                    unsigned int kept_hi_129 = ((flag_64 != 0) ? words[3] : got_129);
                    words[2] = kept_lo_129;
                    words[3] = kept_hi_129;
                    unsigned int flag_65 = lane >> 1 & 1;
                    unsigned int sent_130 = ((flag_65 != 0) ? words[0] : words[2]);
                    unsigned int got_130 = __shfl_xor_sync(0xFFFFFFFF, sent_130, 2);
                    unsigned int kept_lo_130 = ((flag_65 != 0) ? got_130 : words[0]);
                    unsigned int kept_hi_130 = ((flag_65 != 0) ? words[2] : got_130);
                    words[0] = kept_lo_130;
                    words[2] = kept_hi_130;
                    unsigned int sent_131 = ((flag_65 != 0) ? words[1] : words[3]);
                    unsigned int got_131 = __shfl_xor_sync(0xFFFFFFFF, sent_131, 2);
                    unsigned int kept_lo_131 = ((flag_65 != 0) ? got_131 : words[1]);
                    unsigned int kept_hi_131 = ((flag_65 != 0) ? words[3] : got_131);
                    words[1] = kept_lo_131;
                    words[3] = kept_hi_131;
                    if (row0_2 < limit) {
                        reinterpret_cast<int4*>(y2 + (row0_2 * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_66 = lane & 1;
                    unsigned int sent_132 = ((flag_66 != 0) ? words[4] : words[5]);
                    unsigned int got_132 = __shfl_xor_sync(0xFFFFFFFF, sent_132, 1);
                    unsigned int kept_lo_132 = ((flag_66 != 0) ? got_132 : words[4]);
                    unsigned int kept_hi_132 = ((flag_66 != 0) ? words[5] : got_132);
                    words[4] = kept_lo_132;
                    words[5] = kept_hi_132;
                    unsigned int sent_133 = ((flag_66 != 0) ? words[6] : words[7]);
                    unsigned int got_133 = __shfl_xor_sync(0xFFFFFFFF, sent_133, 1);
                    unsigned int kept_lo_133 = ((flag_66 != 0) ? got_133 : words[6]);
                    unsigned int kept_hi_133 = ((flag_66 != 0) ? words[7] : got_133);
                    words[6] = kept_lo_133;
                    words[7] = kept_hi_133;
                    unsigned int flag_67 = lane >> 1 & 1;
                    unsigned int sent_134 = ((flag_67 != 0) ? words[4] : words[6]);
                    unsigned int got_134 = __shfl_xor_sync(0xFFFFFFFF, sent_134, 2);
                    unsigned int kept_lo_134 = ((flag_67 != 0) ? got_134 : words[4]);
                    unsigned int kept_hi_134 = ((flag_67 != 0) ? words[6] : got_134);
                    words[4] = kept_lo_134;
                    words[6] = kept_hi_134;
                    unsigned int sent_135 = ((flag_67 != 0) ? words[5] : words[7]);
                    unsigned int got_135 = __shfl_xor_sync(0xFFFFFFFF, sent_135, 2);
                    unsigned int kept_lo_135 = ((flag_67 != 0) ? got_135 : words[5]);
                    unsigned int kept_hi_135 = ((flag_67 != 0) ? words[7] : got_135);
                    words[5] = kept_lo_135;
                    words[7] = kept_hi_135;
                    if (row0_2 < limit) {
                        reinterpret_cast<int4*>(y2 + (row0_2 * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_160;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_160) : "f"(accum[3] * scale), "f"(accum[2] * scale));
                    words[0] = _cvt_rn_f16x2_f32_160;
                    uint32_t _cvt_rn_f16x2_f32_161;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_161) : "f"(accum[7] * scale), "f"(accum[6] * scale));
                    words[1] = _cvt_rn_f16x2_f32_161;
                    uint32_t _cvt_rn_f16x2_f32_162;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_162) : "f"(accum[11] * scale), "f"(accum[10] * scale));
                    words[2] = _cvt_rn_f16x2_f32_162;
                    uint32_t _cvt_rn_f16x2_f32_163;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_163) : "f"(accum[15] * scale), "f"(accum[14] * scale));
                    words[3] = _cvt_rn_f16x2_f32_163;
                    uint32_t _cvt_rn_f16x2_f32_164;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_164) : "f"(accum[19] * scale), "f"(accum[18] * scale));
                    words[4] = _cvt_rn_f16x2_f32_164;
                    uint32_t _cvt_rn_f16x2_f32_165;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_165) : "f"(accum[23] * scale), "f"(accum[22] * scale));
                    words[5] = _cvt_rn_f16x2_f32_165;
                    uint32_t _cvt_rn_f16x2_f32_166;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_166) : "f"(accum[27] * scale), "f"(accum[26] * scale));
                    words[6] = _cvt_rn_f16x2_f32_166;
                    uint32_t _cvt_rn_f16x2_f32_167;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_167) : "f"(accum[31] * scale), "f"(accum[30] * scale));
                    words[7] = _cvt_rn_f16x2_f32_167;
                    unsigned int flag_68 = lane & 1;
                    unsigned int sent_136 = ((flag_68 != 0) ? words[0] : words[1]);
                    unsigned int got_136 = __shfl_xor_sync(0xFFFFFFFF, sent_136, 1);
                    unsigned int kept_lo_136 = ((flag_68 != 0) ? got_136 : words[0]);
                    unsigned int kept_hi_136 = ((flag_68 != 0) ? words[1] : got_136);
                    words[0] = kept_lo_136;
                    words[1] = kept_hi_136;
                    unsigned int sent_137 = ((flag_68 != 0) ? words[2] : words[3]);
                    unsigned int got_137 = __shfl_xor_sync(0xFFFFFFFF, sent_137, 1);
                    unsigned int kept_lo_137 = ((flag_68 != 0) ? got_137 : words[2]);
                    unsigned int kept_hi_137 = ((flag_68 != 0) ? words[3] : got_137);
                    words[2] = kept_lo_137;
                    words[3] = kept_hi_137;
                    unsigned int flag_69 = lane >> 1 & 1;
                    unsigned int sent_138 = ((flag_69 != 0) ? words[0] : words[2]);
                    unsigned int got_138 = __shfl_xor_sync(0xFFFFFFFF, sent_138, 2);
                    unsigned int kept_lo_138 = ((flag_69 != 0) ? got_138 : words[0]);
                    unsigned int kept_hi_138 = ((flag_69 != 0) ? words[2] : got_138);
                    words[0] = kept_lo_138;
                    words[2] = kept_hi_138;
                    unsigned int sent_139 = ((flag_69 != 0) ? words[1] : words[3]);
                    unsigned int got_139 = __shfl_xor_sync(0xFFFFFFFF, sent_139, 2);
                    unsigned int kept_lo_139 = ((flag_69 != 0) ? got_139 : words[1]);
                    unsigned int kept_hi_139 = ((flag_69 != 0) ? words[3] : got_139);
                    words[1] = kept_lo_139;
                    words[3] = kept_hi_139;
                    if (row0_2 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 8) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_70 = lane & 1;
                    unsigned int sent_140 = ((flag_70 != 0) ? words[4] : words[5]);
                    unsigned int got_140 = __shfl_xor_sync(0xFFFFFFFF, sent_140, 1);
                    unsigned int kept_lo_140 = ((flag_70 != 0) ? got_140 : words[4]);
                    unsigned int kept_hi_140 = ((flag_70 != 0) ? words[5] : got_140);
                    words[4] = kept_lo_140;
                    words[5] = kept_hi_140;
                    unsigned int sent_141 = ((flag_70 != 0) ? words[6] : words[7]);
                    unsigned int got_141 = __shfl_xor_sync(0xFFFFFFFF, sent_141, 1);
                    unsigned int kept_lo_141 = ((flag_70 != 0) ? got_141 : words[6]);
                    unsigned int kept_hi_141 = ((flag_70 != 0) ? words[7] : got_141);
                    words[6] = kept_lo_141;
                    words[7] = kept_hi_141;
                    unsigned int flag_71 = lane >> 1 & 1;
                    unsigned int sent_142 = ((flag_71 != 0) ? words[4] : words[6]);
                    unsigned int got_142 = __shfl_xor_sync(0xFFFFFFFF, sent_142, 2);
                    unsigned int kept_lo_142 = ((flag_71 != 0) ? got_142 : words[4]);
                    unsigned int kept_hi_142 = ((flag_71 != 0) ? words[6] : got_142);
                    words[4] = kept_lo_142;
                    words[6] = kept_hi_142;
                    unsigned int sent_143 = ((flag_71 != 0) ? words[5] : words[7]);
                    unsigned int got_143 = __shfl_xor_sync(0xFFFFFFFF, sent_143, 2);
                    unsigned int kept_lo_143 = ((flag_71 != 0) ? got_143 : words[5]);
                    unsigned int kept_hi_143 = ((flag_71 != 0) ? words[7] : got_143);
                    words[5] = kept_lo_143;
                    words[7] = kept_hi_143;
                    if (row0_2 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 8) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_168;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_168) : "f"(accum[33] * scale), "f"(accum[32] * scale));
                    words[0] = _cvt_rn_f16x2_f32_168;
                    uint32_t _cvt_rn_f16x2_f32_169;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_169) : "f"(accum[37] * scale), "f"(accum[36] * scale));
                    words[1] = _cvt_rn_f16x2_f32_169;
                    uint32_t _cvt_rn_f16x2_f32_170;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_170) : "f"(accum[41] * scale), "f"(accum[40] * scale));
                    words[2] = _cvt_rn_f16x2_f32_170;
                    uint32_t _cvt_rn_f16x2_f32_171;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_171) : "f"(accum[45] * scale), "f"(accum[44] * scale));
                    words[3] = _cvt_rn_f16x2_f32_171;
                    uint32_t _cvt_rn_f16x2_f32_172;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_172) : "f"(accum[49] * scale), "f"(accum[48] * scale));
                    words[4] = _cvt_rn_f16x2_f32_172;
                    uint32_t _cvt_rn_f16x2_f32_173;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_173) : "f"(accum[53] * scale), "f"(accum[52] * scale));
                    words[5] = _cvt_rn_f16x2_f32_173;
                    uint32_t _cvt_rn_f16x2_f32_174;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_174) : "f"(accum[57] * scale), "f"(accum[56] * scale));
                    words[6] = _cvt_rn_f16x2_f32_174;
                    uint32_t _cvt_rn_f16x2_f32_175;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_175) : "f"(accum[61] * scale), "f"(accum[60] * scale));
                    words[7] = _cvt_rn_f16x2_f32_175;
                    unsigned int flag_72 = lane & 1;
                    unsigned int sent_144 = ((flag_72 != 0) ? words[0] : words[1]);
                    unsigned int got_144 = __shfl_xor_sync(0xFFFFFFFF, sent_144, 1);
                    unsigned int kept_lo_144 = ((flag_72 != 0) ? got_144 : words[0]);
                    unsigned int kept_hi_144 = ((flag_72 != 0) ? words[1] : got_144);
                    words[0] = kept_lo_144;
                    words[1] = kept_hi_144;
                    unsigned int sent_145 = ((flag_72 != 0) ? words[2] : words[3]);
                    unsigned int got_145 = __shfl_xor_sync(0xFFFFFFFF, sent_145, 1);
                    unsigned int kept_lo_145 = ((flag_72 != 0) ? got_145 : words[2]);
                    unsigned int kept_hi_145 = ((flag_72 != 0) ? words[3] : got_145);
                    words[2] = kept_lo_145;
                    words[3] = kept_hi_145;
                    unsigned int flag_73 = lane >> 1 & 1;
                    unsigned int sent_146 = ((flag_73 != 0) ? words[0] : words[2]);
                    unsigned int got_146 = __shfl_xor_sync(0xFFFFFFFF, sent_146, 2);
                    unsigned int kept_lo_146 = ((flag_73 != 0) ? got_146 : words[0]);
                    unsigned int kept_hi_146 = ((flag_73 != 0) ? words[2] : got_146);
                    words[0] = kept_lo_146;
                    words[2] = kept_hi_146;
                    unsigned int sent_147 = ((flag_73 != 0) ? words[1] : words[3]);
                    unsigned int got_147 = __shfl_xor_sync(0xFFFFFFFF, sent_147, 2);
                    unsigned int kept_lo_147 = ((flag_73 != 0) ? got_147 : words[1]);
                    unsigned int kept_hi_147 = ((flag_73 != 0) ? words[3] : got_147);
                    words[1] = kept_lo_147;
                    words[3] = kept_hi_147;
                    if (row0_2 + 16 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 16) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_74 = lane & 1;
                    unsigned int sent_148 = ((flag_74 != 0) ? words[4] : words[5]);
                    unsigned int got_148 = __shfl_xor_sync(0xFFFFFFFF, sent_148, 1);
                    unsigned int kept_lo_148 = ((flag_74 != 0) ? got_148 : words[4]);
                    unsigned int kept_hi_148 = ((flag_74 != 0) ? words[5] : got_148);
                    words[4] = kept_lo_148;
                    words[5] = kept_hi_148;
                    unsigned int sent_149 = ((flag_74 != 0) ? words[6] : words[7]);
                    unsigned int got_149 = __shfl_xor_sync(0xFFFFFFFF, sent_149, 1);
                    unsigned int kept_lo_149 = ((flag_74 != 0) ? got_149 : words[6]);
                    unsigned int kept_hi_149 = ((flag_74 != 0) ? words[7] : got_149);
                    words[6] = kept_lo_149;
                    words[7] = kept_hi_149;
                    unsigned int flag_75 = lane >> 1 & 1;
                    unsigned int sent_150 = ((flag_75 != 0) ? words[4] : words[6]);
                    unsigned int got_150 = __shfl_xor_sync(0xFFFFFFFF, sent_150, 2);
                    unsigned int kept_lo_150 = ((flag_75 != 0) ? got_150 : words[4]);
                    unsigned int kept_hi_150 = ((flag_75 != 0) ? words[6] : got_150);
                    words[4] = kept_lo_150;
                    words[6] = kept_hi_150;
                    unsigned int sent_151 = ((flag_75 != 0) ? words[5] : words[7]);
                    unsigned int got_151 = __shfl_xor_sync(0xFFFFFFFF, sent_151, 2);
                    unsigned int kept_lo_151 = ((flag_75 != 0) ? got_151 : words[5]);
                    unsigned int kept_hi_151 = ((flag_75 != 0) ? words[7] : got_151);
                    words[5] = kept_lo_151;
                    words[7] = kept_hi_151;
                    if (row0_2 + 16 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 16) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_176;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_176) : "f"(accum[35] * scale), "f"(accum[34] * scale));
                    words[0] = _cvt_rn_f16x2_f32_176;
                    uint32_t _cvt_rn_f16x2_f32_177;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_177) : "f"(accum[39] * scale), "f"(accum[38] * scale));
                    words[1] = _cvt_rn_f16x2_f32_177;
                    uint32_t _cvt_rn_f16x2_f32_178;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_178) : "f"(accum[43] * scale), "f"(accum[42] * scale));
                    words[2] = _cvt_rn_f16x2_f32_178;
                    uint32_t _cvt_rn_f16x2_f32_179;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_179) : "f"(accum[47] * scale), "f"(accum[46] * scale));
                    words[3] = _cvt_rn_f16x2_f32_179;
                    uint32_t _cvt_rn_f16x2_f32_180;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_180) : "f"(accum[51] * scale), "f"(accum[50] * scale));
                    words[4] = _cvt_rn_f16x2_f32_180;
                    uint32_t _cvt_rn_f16x2_f32_181;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_181) : "f"(accum[55] * scale), "f"(accum[54] * scale));
                    words[5] = _cvt_rn_f16x2_f32_181;
                    uint32_t _cvt_rn_f16x2_f32_182;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_182) : "f"(accum[59] * scale), "f"(accum[58] * scale));
                    words[6] = _cvt_rn_f16x2_f32_182;
                    uint32_t _cvt_rn_f16x2_f32_183;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_183) : "f"(accum[63] * scale), "f"(accum[62] * scale));
                    words[7] = _cvt_rn_f16x2_f32_183;
                    unsigned int flag_76 = lane & 1;
                    unsigned int sent_152 = ((flag_76 != 0) ? words[0] : words[1]);
                    unsigned int got_152 = __shfl_xor_sync(0xFFFFFFFF, sent_152, 1);
                    unsigned int kept_lo_152 = ((flag_76 != 0) ? got_152 : words[0]);
                    unsigned int kept_hi_152 = ((flag_76 != 0) ? words[1] : got_152);
                    words[0] = kept_lo_152;
                    words[1] = kept_hi_152;
                    unsigned int sent_153 = ((flag_76 != 0) ? words[2] : words[3]);
                    unsigned int got_153 = __shfl_xor_sync(0xFFFFFFFF, sent_153, 1);
                    unsigned int kept_lo_153 = ((flag_76 != 0) ? got_153 : words[2]);
                    unsigned int kept_hi_153 = ((flag_76 != 0) ? words[3] : got_153);
                    words[2] = kept_lo_153;
                    words[3] = kept_hi_153;
                    unsigned int flag_77 = lane >> 1 & 1;
                    unsigned int sent_154 = ((flag_77 != 0) ? words[0] : words[2]);
                    unsigned int got_154 = __shfl_xor_sync(0xFFFFFFFF, sent_154, 2);
                    unsigned int kept_lo_154 = ((flag_77 != 0) ? got_154 : words[0]);
                    unsigned int kept_hi_154 = ((flag_77 != 0) ? words[2] : got_154);
                    words[0] = kept_lo_154;
                    words[2] = kept_hi_154;
                    unsigned int sent_155 = ((flag_77 != 0) ? words[1] : words[3]);
                    unsigned int got_155 = __shfl_xor_sync(0xFFFFFFFF, sent_155, 2);
                    unsigned int kept_lo_155 = ((flag_77 != 0) ? got_155 : words[1]);
                    unsigned int kept_hi_155 = ((flag_77 != 0) ? words[3] : got_155);
                    words[1] = kept_lo_155;
                    words[3] = kept_hi_155;
                    if (row0_2 + 16 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 16 + 8) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_78 = lane & 1;
                    unsigned int sent_156 = ((flag_78 != 0) ? words[4] : words[5]);
                    unsigned int got_156 = __shfl_xor_sync(0xFFFFFFFF, sent_156, 1);
                    unsigned int kept_lo_156 = ((flag_78 != 0) ? got_156 : words[4]);
                    unsigned int kept_hi_156 = ((flag_78 != 0) ? words[5] : got_156);
                    words[4] = kept_lo_156;
                    words[5] = kept_hi_156;
                    unsigned int sent_157 = ((flag_78 != 0) ? words[6] : words[7]);
                    unsigned int got_157 = __shfl_xor_sync(0xFFFFFFFF, sent_157, 1);
                    unsigned int kept_lo_157 = ((flag_78 != 0) ? got_157 : words[6]);
                    unsigned int kept_hi_157 = ((flag_78 != 0) ? words[7] : got_157);
                    words[6] = kept_lo_157;
                    words[7] = kept_hi_157;
                    unsigned int flag_79 = lane >> 1 & 1;
                    unsigned int sent_158 = ((flag_79 != 0) ? words[4] : words[6]);
                    unsigned int got_158 = __shfl_xor_sync(0xFFFFFFFF, sent_158, 2);
                    unsigned int kept_lo_158 = ((flag_79 != 0) ? got_158 : words[4]);
                    unsigned int kept_hi_158 = ((flag_79 != 0) ? words[6] : got_158);
                    words[4] = kept_lo_158;
                    words[6] = kept_hi_158;
                    unsigned int sent_159 = ((flag_79 != 0) ? words[5] : words[7]);
                    unsigned int got_159 = __shfl_xor_sync(0xFFFFFFFF, sent_159, 2);
                    unsigned int kept_lo_159 = ((flag_79 != 0) ? got_159 : words[5]);
                    unsigned int kept_hi_159 = ((flag_79 != 0) ? words[7] : got_159);
                    words[5] = kept_lo_159;
                    words[7] = kept_hi_159;
                    if (row0_2 + 16 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 16 + 8) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_184;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_184) : "f"(accum[65] * scale), "f"(accum[64] * scale));
                    words[0] = _cvt_rn_f16x2_f32_184;
                    uint32_t _cvt_rn_f16x2_f32_185;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_185) : "f"(accum[69] * scale), "f"(accum[68] * scale));
                    words[1] = _cvt_rn_f16x2_f32_185;
                    uint32_t _cvt_rn_f16x2_f32_186;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_186) : "f"(accum[73] * scale), "f"(accum[72] * scale));
                    words[2] = _cvt_rn_f16x2_f32_186;
                    uint32_t _cvt_rn_f16x2_f32_187;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_187) : "f"(accum[77] * scale), "f"(accum[76] * scale));
                    words[3] = _cvt_rn_f16x2_f32_187;
                    uint32_t _cvt_rn_f16x2_f32_188;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_188) : "f"(accum[81] * scale), "f"(accum[80] * scale));
                    words[4] = _cvt_rn_f16x2_f32_188;
                    uint32_t _cvt_rn_f16x2_f32_189;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_189) : "f"(accum[85] * scale), "f"(accum[84] * scale));
                    words[5] = _cvt_rn_f16x2_f32_189;
                    uint32_t _cvt_rn_f16x2_f32_190;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_190) : "f"(accum[89] * scale), "f"(accum[88] * scale));
                    words[6] = _cvt_rn_f16x2_f32_190;
                    uint32_t _cvt_rn_f16x2_f32_191;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_191) : "f"(accum[93] * scale), "f"(accum[92] * scale));
                    words[7] = _cvt_rn_f16x2_f32_191;
                    unsigned int flag_80 = lane & 1;
                    unsigned int sent_160 = ((flag_80 != 0) ? words[0] : words[1]);
                    unsigned int got_160 = __shfl_xor_sync(0xFFFFFFFF, sent_160, 1);
                    unsigned int kept_lo_160 = ((flag_80 != 0) ? got_160 : words[0]);
                    unsigned int kept_hi_160 = ((flag_80 != 0) ? words[1] : got_160);
                    words[0] = kept_lo_160;
                    words[1] = kept_hi_160;
                    unsigned int sent_161 = ((flag_80 != 0) ? words[2] : words[3]);
                    unsigned int got_161 = __shfl_xor_sync(0xFFFFFFFF, sent_161, 1);
                    unsigned int kept_lo_161 = ((flag_80 != 0) ? got_161 : words[2]);
                    unsigned int kept_hi_161 = ((flag_80 != 0) ? words[3] : got_161);
                    words[2] = kept_lo_161;
                    words[3] = kept_hi_161;
                    unsigned int flag_81 = lane >> 1 & 1;
                    unsigned int sent_162 = ((flag_81 != 0) ? words[0] : words[2]);
                    unsigned int got_162 = __shfl_xor_sync(0xFFFFFFFF, sent_162, 2);
                    unsigned int kept_lo_162 = ((flag_81 != 0) ? got_162 : words[0]);
                    unsigned int kept_hi_162 = ((flag_81 != 0) ? words[2] : got_162);
                    words[0] = kept_lo_162;
                    words[2] = kept_hi_162;
                    unsigned int sent_163 = ((flag_81 != 0) ? words[1] : words[3]);
                    unsigned int got_163 = __shfl_xor_sync(0xFFFFFFFF, sent_163, 2);
                    unsigned int kept_lo_163 = ((flag_81 != 0) ? got_163 : words[1]);
                    unsigned int kept_hi_163 = ((flag_81 != 0) ? words[3] : got_163);
                    words[1] = kept_lo_163;
                    words[3] = kept_hi_163;
                    if (row0_2 + 32 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 32) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_82 = lane & 1;
                    unsigned int sent_164 = ((flag_82 != 0) ? words[4] : words[5]);
                    unsigned int got_164 = __shfl_xor_sync(0xFFFFFFFF, sent_164, 1);
                    unsigned int kept_lo_164 = ((flag_82 != 0) ? got_164 : words[4]);
                    unsigned int kept_hi_164 = ((flag_82 != 0) ? words[5] : got_164);
                    words[4] = kept_lo_164;
                    words[5] = kept_hi_164;
                    unsigned int sent_165 = ((flag_82 != 0) ? words[6] : words[7]);
                    unsigned int got_165 = __shfl_xor_sync(0xFFFFFFFF, sent_165, 1);
                    unsigned int kept_lo_165 = ((flag_82 != 0) ? got_165 : words[6]);
                    unsigned int kept_hi_165 = ((flag_82 != 0) ? words[7] : got_165);
                    words[6] = kept_lo_165;
                    words[7] = kept_hi_165;
                    unsigned int flag_83 = lane >> 1 & 1;
                    unsigned int sent_166 = ((flag_83 != 0) ? words[4] : words[6]);
                    unsigned int got_166 = __shfl_xor_sync(0xFFFFFFFF, sent_166, 2);
                    unsigned int kept_lo_166 = ((flag_83 != 0) ? got_166 : words[4]);
                    unsigned int kept_hi_166 = ((flag_83 != 0) ? words[6] : got_166);
                    words[4] = kept_lo_166;
                    words[6] = kept_hi_166;
                    unsigned int sent_167 = ((flag_83 != 0) ? words[5] : words[7]);
                    unsigned int got_167 = __shfl_xor_sync(0xFFFFFFFF, sent_167, 2);
                    unsigned int kept_lo_167 = ((flag_83 != 0) ? got_167 : words[5]);
                    unsigned int kept_hi_167 = ((flag_83 != 0) ? words[7] : got_167);
                    words[5] = kept_lo_167;
                    words[7] = kept_hi_167;
                    if (row0_2 + 32 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 32) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_192;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_192) : "f"(accum[67] * scale), "f"(accum[66] * scale));
                    words[0] = _cvt_rn_f16x2_f32_192;
                    uint32_t _cvt_rn_f16x2_f32_193;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_193) : "f"(accum[71] * scale), "f"(accum[70] * scale));
                    words[1] = _cvt_rn_f16x2_f32_193;
                    uint32_t _cvt_rn_f16x2_f32_194;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_194) : "f"(accum[75] * scale), "f"(accum[74] * scale));
                    words[2] = _cvt_rn_f16x2_f32_194;
                    uint32_t _cvt_rn_f16x2_f32_195;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_195) : "f"(accum[79] * scale), "f"(accum[78] * scale));
                    words[3] = _cvt_rn_f16x2_f32_195;
                    uint32_t _cvt_rn_f16x2_f32_196;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_196) : "f"(accum[83] * scale), "f"(accum[82] * scale));
                    words[4] = _cvt_rn_f16x2_f32_196;
                    uint32_t _cvt_rn_f16x2_f32_197;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_197) : "f"(accum[87] * scale), "f"(accum[86] * scale));
                    words[5] = _cvt_rn_f16x2_f32_197;
                    uint32_t _cvt_rn_f16x2_f32_198;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_198) : "f"(accum[91] * scale), "f"(accum[90] * scale));
                    words[6] = _cvt_rn_f16x2_f32_198;
                    uint32_t _cvt_rn_f16x2_f32_199;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_199) : "f"(accum[95] * scale), "f"(accum[94] * scale));
                    words[7] = _cvt_rn_f16x2_f32_199;
                    unsigned int flag_84 = lane & 1;
                    unsigned int sent_168 = ((flag_84 != 0) ? words[0] : words[1]);
                    unsigned int got_168 = __shfl_xor_sync(0xFFFFFFFF, sent_168, 1);
                    unsigned int kept_lo_168 = ((flag_84 != 0) ? got_168 : words[0]);
                    unsigned int kept_hi_168 = ((flag_84 != 0) ? words[1] : got_168);
                    words[0] = kept_lo_168;
                    words[1] = kept_hi_168;
                    unsigned int sent_169 = ((flag_84 != 0) ? words[2] : words[3]);
                    unsigned int got_169 = __shfl_xor_sync(0xFFFFFFFF, sent_169, 1);
                    unsigned int kept_lo_169 = ((flag_84 != 0) ? got_169 : words[2]);
                    unsigned int kept_hi_169 = ((flag_84 != 0) ? words[3] : got_169);
                    words[2] = kept_lo_169;
                    words[3] = kept_hi_169;
                    unsigned int flag_85 = lane >> 1 & 1;
                    unsigned int sent_170 = ((flag_85 != 0) ? words[0] : words[2]);
                    unsigned int got_170 = __shfl_xor_sync(0xFFFFFFFF, sent_170, 2);
                    unsigned int kept_lo_170 = ((flag_85 != 0) ? got_170 : words[0]);
                    unsigned int kept_hi_170 = ((flag_85 != 0) ? words[2] : got_170);
                    words[0] = kept_lo_170;
                    words[2] = kept_hi_170;
                    unsigned int sent_171 = ((flag_85 != 0) ? words[1] : words[3]);
                    unsigned int got_171 = __shfl_xor_sync(0xFFFFFFFF, sent_171, 2);
                    unsigned int kept_lo_171 = ((flag_85 != 0) ? got_171 : words[1]);
                    unsigned int kept_hi_171 = ((flag_85 != 0) ? words[3] : got_171);
                    words[1] = kept_lo_171;
                    words[3] = kept_hi_171;
                    if (row0_2 + 32 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 32 + 8) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_86 = lane & 1;
                    unsigned int sent_172 = ((flag_86 != 0) ? words[4] : words[5]);
                    unsigned int got_172 = __shfl_xor_sync(0xFFFFFFFF, sent_172, 1);
                    unsigned int kept_lo_172 = ((flag_86 != 0) ? got_172 : words[4]);
                    unsigned int kept_hi_172 = ((flag_86 != 0) ? words[5] : got_172);
                    words[4] = kept_lo_172;
                    words[5] = kept_hi_172;
                    unsigned int sent_173 = ((flag_86 != 0) ? words[6] : words[7]);
                    unsigned int got_173 = __shfl_xor_sync(0xFFFFFFFF, sent_173, 1);
                    unsigned int kept_lo_173 = ((flag_86 != 0) ? got_173 : words[6]);
                    unsigned int kept_hi_173 = ((flag_86 != 0) ? words[7] : got_173);
                    words[6] = kept_lo_173;
                    words[7] = kept_hi_173;
                    unsigned int flag_87 = lane >> 1 & 1;
                    unsigned int sent_174 = ((flag_87 != 0) ? words[4] : words[6]);
                    unsigned int got_174 = __shfl_xor_sync(0xFFFFFFFF, sent_174, 2);
                    unsigned int kept_lo_174 = ((flag_87 != 0) ? got_174 : words[4]);
                    unsigned int kept_hi_174 = ((flag_87 != 0) ? words[6] : got_174);
                    words[4] = kept_lo_174;
                    words[6] = kept_hi_174;
                    unsigned int sent_175 = ((flag_87 != 0) ? words[5] : words[7]);
                    unsigned int got_175 = __shfl_xor_sync(0xFFFFFFFF, sent_175, 2);
                    unsigned int kept_lo_175 = ((flag_87 != 0) ? got_175 : words[5]);
                    unsigned int kept_hi_175 = ((flag_87 != 0) ? words[7] : got_175);
                    words[5] = kept_lo_175;
                    words[7] = kept_hi_175;
                    if (row0_2 + 32 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 32 + 8) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_200;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_200) : "f"(accum[97] * scale), "f"(accum[96] * scale));
                    words[0] = _cvt_rn_f16x2_f32_200;
                    uint32_t _cvt_rn_f16x2_f32_201;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_201) : "f"(accum[101] * scale), "f"(accum[100] * scale));
                    words[1] = _cvt_rn_f16x2_f32_201;
                    uint32_t _cvt_rn_f16x2_f32_202;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_202) : "f"(accum[105] * scale), "f"(accum[104] * scale));
                    words[2] = _cvt_rn_f16x2_f32_202;
                    uint32_t _cvt_rn_f16x2_f32_203;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_203) : "f"(accum[109] * scale), "f"(accum[108] * scale));
                    words[3] = _cvt_rn_f16x2_f32_203;
                    uint32_t _cvt_rn_f16x2_f32_204;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_204) : "f"(accum[113] * scale), "f"(accum[112] * scale));
                    words[4] = _cvt_rn_f16x2_f32_204;
                    uint32_t _cvt_rn_f16x2_f32_205;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_205) : "f"(accum[117] * scale), "f"(accum[116] * scale));
                    words[5] = _cvt_rn_f16x2_f32_205;
                    uint32_t _cvt_rn_f16x2_f32_206;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_206) : "f"(accum[121] * scale), "f"(accum[120] * scale));
                    words[6] = _cvt_rn_f16x2_f32_206;
                    uint32_t _cvt_rn_f16x2_f32_207;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_207) : "f"(accum[125] * scale), "f"(accum[124] * scale));
                    words[7] = _cvt_rn_f16x2_f32_207;
                    unsigned int flag_88 = lane & 1;
                    unsigned int sent_176 = ((flag_88 != 0) ? words[0] : words[1]);
                    unsigned int got_176 = __shfl_xor_sync(0xFFFFFFFF, sent_176, 1);
                    unsigned int kept_lo_176 = ((flag_88 != 0) ? got_176 : words[0]);
                    unsigned int kept_hi_176 = ((flag_88 != 0) ? words[1] : got_176);
                    words[0] = kept_lo_176;
                    words[1] = kept_hi_176;
                    unsigned int sent_177 = ((flag_88 != 0) ? words[2] : words[3]);
                    unsigned int got_177 = __shfl_xor_sync(0xFFFFFFFF, sent_177, 1);
                    unsigned int kept_lo_177 = ((flag_88 != 0) ? got_177 : words[2]);
                    unsigned int kept_hi_177 = ((flag_88 != 0) ? words[3] : got_177);
                    words[2] = kept_lo_177;
                    words[3] = kept_hi_177;
                    unsigned int flag_89 = lane >> 1 & 1;
                    unsigned int sent_178 = ((flag_89 != 0) ? words[0] : words[2]);
                    unsigned int got_178 = __shfl_xor_sync(0xFFFFFFFF, sent_178, 2);
                    unsigned int kept_lo_178 = ((flag_89 != 0) ? got_178 : words[0]);
                    unsigned int kept_hi_178 = ((flag_89 != 0) ? words[2] : got_178);
                    words[0] = kept_lo_178;
                    words[2] = kept_hi_178;
                    unsigned int sent_179 = ((flag_89 != 0) ? words[1] : words[3]);
                    unsigned int got_179 = __shfl_xor_sync(0xFFFFFFFF, sent_179, 2);
                    unsigned int kept_lo_179 = ((flag_89 != 0) ? got_179 : words[1]);
                    unsigned int kept_hi_179 = ((flag_89 != 0) ? words[3] : got_179);
                    words[1] = kept_lo_179;
                    words[3] = kept_hi_179;
                    if (row0_2 + 48 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 48) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_90 = lane & 1;
                    unsigned int sent_180 = ((flag_90 != 0) ? words[4] : words[5]);
                    unsigned int got_180 = __shfl_xor_sync(0xFFFFFFFF, sent_180, 1);
                    unsigned int kept_lo_180 = ((flag_90 != 0) ? got_180 : words[4]);
                    unsigned int kept_hi_180 = ((flag_90 != 0) ? words[5] : got_180);
                    words[4] = kept_lo_180;
                    words[5] = kept_hi_180;
                    unsigned int sent_181 = ((flag_90 != 0) ? words[6] : words[7]);
                    unsigned int got_181 = __shfl_xor_sync(0xFFFFFFFF, sent_181, 1);
                    unsigned int kept_lo_181 = ((flag_90 != 0) ? got_181 : words[6]);
                    unsigned int kept_hi_181 = ((flag_90 != 0) ? words[7] : got_181);
                    words[6] = kept_lo_181;
                    words[7] = kept_hi_181;
                    unsigned int flag_91 = lane >> 1 & 1;
                    unsigned int sent_182 = ((flag_91 != 0) ? words[4] : words[6]);
                    unsigned int got_182 = __shfl_xor_sync(0xFFFFFFFF, sent_182, 2);
                    unsigned int kept_lo_182 = ((flag_91 != 0) ? got_182 : words[4]);
                    unsigned int kept_hi_182 = ((flag_91 != 0) ? words[6] : got_182);
                    words[4] = kept_lo_182;
                    words[6] = kept_hi_182;
                    unsigned int sent_183 = ((flag_91 != 0) ? words[5] : words[7]);
                    unsigned int got_183 = __shfl_xor_sync(0xFFFFFFFF, sent_183, 2);
                    unsigned int kept_lo_183 = ((flag_91 != 0) ? got_183 : words[5]);
                    unsigned int kept_hi_183 = ((flag_91 != 0) ? words[7] : got_183);
                    words[5] = kept_lo_183;
                    words[7] = kept_hi_183;
                    if (row0_2 + 48 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 48) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                    uint32_t _cvt_rn_f16x2_f32_208;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_208) : "f"(accum[99] * scale), "f"(accum[98] * scale));
                    words[0] = _cvt_rn_f16x2_f32_208;
                    uint32_t _cvt_rn_f16x2_f32_209;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_209) : "f"(accum[103] * scale), "f"(accum[102] * scale));
                    words[1] = _cvt_rn_f16x2_f32_209;
                    uint32_t _cvt_rn_f16x2_f32_210;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_210) : "f"(accum[107] * scale), "f"(accum[106] * scale));
                    words[2] = _cvt_rn_f16x2_f32_210;
                    uint32_t _cvt_rn_f16x2_f32_211;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_211) : "f"(accum[111] * scale), "f"(accum[110] * scale));
                    words[3] = _cvt_rn_f16x2_f32_211;
                    uint32_t _cvt_rn_f16x2_f32_212;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_212) : "f"(accum[115] * scale), "f"(accum[114] * scale));
                    words[4] = _cvt_rn_f16x2_f32_212;
                    uint32_t _cvt_rn_f16x2_f32_213;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_213) : "f"(accum[119] * scale), "f"(accum[118] * scale));
                    words[5] = _cvt_rn_f16x2_f32_213;
                    uint32_t _cvt_rn_f16x2_f32_214;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_214) : "f"(accum[123] * scale), "f"(accum[122] * scale));
                    words[6] = _cvt_rn_f16x2_f32_214;
                    uint32_t _cvt_rn_f16x2_f32_215;
                    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_215) : "f"(accum[127] * scale), "f"(accum[126] * scale));
                    words[7] = _cvt_rn_f16x2_f32_215;
                    unsigned int flag_92 = lane & 1;
                    unsigned int sent_184 = ((flag_92 != 0) ? words[0] : words[1]);
                    unsigned int got_184 = __shfl_xor_sync(0xFFFFFFFF, sent_184, 1);
                    unsigned int kept_lo_184 = ((flag_92 != 0) ? got_184 : words[0]);
                    unsigned int kept_hi_184 = ((flag_92 != 0) ? words[1] : got_184);
                    words[0] = kept_lo_184;
                    words[1] = kept_hi_184;
                    unsigned int sent_185 = ((flag_92 != 0) ? words[2] : words[3]);
                    unsigned int got_185 = __shfl_xor_sync(0xFFFFFFFF, sent_185, 1);
                    unsigned int kept_lo_185 = ((flag_92 != 0) ? got_185 : words[2]);
                    unsigned int kept_hi_185 = ((flag_92 != 0) ? words[3] : got_185);
                    words[2] = kept_lo_185;
                    words[3] = kept_hi_185;
                    unsigned int flag_93 = lane >> 1 & 1;
                    unsigned int sent_186 = ((flag_93 != 0) ? words[0] : words[2]);
                    unsigned int got_186 = __shfl_xor_sync(0xFFFFFFFF, sent_186, 2);
                    unsigned int kept_lo_186 = ((flag_93 != 0) ? got_186 : words[0]);
                    unsigned int kept_hi_186 = ((flag_93 != 0) ? words[2] : got_186);
                    words[0] = kept_lo_186;
                    words[2] = kept_hi_186;
                    unsigned int sent_187 = ((flag_93 != 0) ? words[1] : words[3]);
                    unsigned int got_187 = __shfl_xor_sync(0xFFFFFFFF, sent_187, 2);
                    unsigned int kept_lo_187 = ((flag_93 != 0) ? got_187 : words[1]);
                    unsigned int kept_hi_187 = ((flag_93 != 0) ? words[3] : got_187);
                    words[1] = kept_lo_187;
                    words[3] = kept_hi_187;
                    if (row0_2 + 48 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 48 + 8) * 1024 + col0_2) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
                    }
                    unsigned int flag_94 = lane & 1;
                    unsigned int sent_188 = ((flag_94 != 0) ? words[4] : words[5]);
                    unsigned int got_188 = __shfl_xor_sync(0xFFFFFFFF, sent_188, 1);
                    unsigned int kept_lo_188 = ((flag_94 != 0) ? got_188 : words[4]);
                    unsigned int kept_hi_188 = ((flag_94 != 0) ? words[5] : got_188);
                    words[4] = kept_lo_188;
                    words[5] = kept_hi_188;
                    unsigned int sent_189 = ((flag_94 != 0) ? words[6] : words[7]);
                    unsigned int got_189 = __shfl_xor_sync(0xFFFFFFFF, sent_189, 1);
                    unsigned int kept_lo_189 = ((flag_94 != 0) ? got_189 : words[6]);
                    unsigned int kept_hi_189 = ((flag_94 != 0) ? words[7] : got_189);
                    words[6] = kept_lo_189;
                    words[7] = kept_hi_189;
                    unsigned int flag_95 = lane >> 1 & 1;
                    unsigned int sent_190 = ((flag_95 != 0) ? words[4] : words[6]);
                    unsigned int got_190 = __shfl_xor_sync(0xFFFFFFFF, sent_190, 2);
                    unsigned int kept_lo_190 = ((flag_95 != 0) ? got_190 : words[4]);
                    unsigned int kept_hi_190 = ((flag_95 != 0) ? words[6] : got_190);
                    words[4] = kept_lo_190;
                    words[6] = kept_hi_190;
                    unsigned int sent_191 = ((flag_95 != 0) ? words[5] : words[7]);
                    unsigned int got_191 = __shfl_xor_sync(0xFFFFFFFF, sent_191, 2);
                    unsigned int kept_lo_191 = ((flag_95 != 0) ? got_191 : words[5]);
                    unsigned int kept_hi_191 = ((flag_95 != 0) ? words[7] : got_191);
                    words[5] = kept_lo_191;
                    words[7] = kept_hi_191;
                    if (row0_2 + 48 + 8 < limit) {
                        reinterpret_cast<int4*>(y2 + ((row0_2 + 48 + 8) * 1024 + col0_2 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
