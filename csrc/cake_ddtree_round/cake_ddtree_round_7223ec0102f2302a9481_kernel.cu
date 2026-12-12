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
kernel_cake_ddtree_round_7223ec0102f2302a9481(const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap SX, const __grid_constant__ CUtensorMap W0, const __grid_constant__ CUtensorMap SW0, unsigned int* __restrict__ y0, float* __restrict__ layer_gx, float* __restrict__ layer_gw, int M, int slot, int layer)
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
    int total = num_m_tiles * 40;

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
                    int gm = 4;
                    int by_n = 0;
                    if (num_m_tiles <= 16) {
                        by_n = 1;
                        gm = 4;
                    }
                    int band_dim = ((by_n != 0) ? 40 : num_m_tiles);
                    int other = ((by_n != 0) ? num_m_tiles : 40);
                    int band = tile / (gm * other);
                    int rest = tile - band * (gm * other);
                    int band_len = ((band_dim - band * gm < gm) ? band_dim - band * gm : gm);
                    int inner = band * gm + rest % band_len;
                    int outer = rest / band_len;
                    int tile_m = ((by_n != 0) ? outer : inner);
                    int tile_n = ((by_n != 0) ? inner : outer);
                    if (elect_sync()) {
                        #pragma unroll 1
                        for (int kp = 0; kp < 12; kp++) {
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 36864);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), kp * 4 * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_2d_gmem2smem(SFA_addr + (unsigned int)((kp & 1) * 8192), (&SX), kp * 32, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), kp * 4 * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(SFB_addr + (unsigned int)((kp & 1) * 4096), (&SW0), kp * 32, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 1) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), (kp * 4 + 1) * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 2) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), (kp * 4 + 2) * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 3) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W0), (kp * 4 + 3) * 64, tile_n * 128, slot, full_addr + (load_stage) * 8);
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
                int gm_1 = 4;
                int by_n_1 = 0;
                if (num_m_tiles <= 16) {
                    by_n_1 = 1;
                    gm_1 = 4;
                }
                int band_dim_1 = ((by_n_1 != 0) ? 40 : num_m_tiles);
                int other_1 = ((by_n_1 != 0) ? num_m_tiles : 40);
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
                for (int kp_1 = 0; kp_1 < 12; kp_1++) {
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
                int entry = 3;
                int n_tile = tile_n_1;
                float scale = layer_gx[layer * 8 + entry] * layer_gw[layer * 8 + entry];
                int limit = ((1) ? M : ((scale < -1.0f) ? M : 0));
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
                    reinterpret_cast<int4*>(y0 + (row0 * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + (row0 * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 8) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 8) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 16) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 16) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 16 + 8) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 16 + 8) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 32) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 32) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 32 + 8) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 32 + 8) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 48) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 48) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 48 + 8) * 5120 + col0) / 2)[0] = reinterpret_cast<int4*>(words + 0)[0];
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
                    reinterpret_cast<int4*>(y0 + ((row0 + 48 + 8) * 5120 + col0 + 32) / 2)[0] = reinterpret_cast<int4*>(words + 4)[0];
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
