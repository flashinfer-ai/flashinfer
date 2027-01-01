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


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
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


__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) void
kernel_cake_ddtree_round_9ba40bf012fc301625e1(const __grid_constant__ CUtensorMap X, const __grid_constant__ CUtensorMap SX, const __grid_constant__ CUtensorMap W_gate, const __grid_constant__ CUtensorMap SW_gate, const __grid_constant__ CUtensorMap W_up, const __grid_constant__ CUtensorMap SW_up, unsigned int* __restrict__ packed, uint8_t* __restrict__ sf, float* __restrict__ layer_gx, float* __restrict__ layer_gw, int M, int slot, int layer)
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
    int total = num_m_tiles * 272;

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
                    int band_dim = ((by_n != 0) ? 272 : num_m_tiles);
                    int other = ((by_n != 0) ? num_m_tiles : 272);
                    int band = tile / (gm * other);
                    int rest = tile - band * (gm * other);
                    int band_len = ((band_dim - band * gm < gm) ? band_dim - band * gm : gm);
                    int inner = band * gm + rest % band_len;
                    int outer = rest / band_len;
                    int tile_m = ((by_n != 0) ? outer : inner);
                    int f_tile = ((by_n != 0) ? inner : outer);
                    if (elect_sync()) {
                        #pragma unroll 1
                        for (int kp = 0; kp < 10; kp++) {
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 36864);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), kp * 4 * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_2d_gmem2smem(SFA_addr + (unsigned int)((kp & 1) * 8192), (&SX), kp * 32, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W_gate), kp * 4 * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(SFB_addr + (unsigned int)((kp & 1) * 4096), (&SW_gate), kp * 32, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192 + 4096, (&W_up), kp * 4 * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(SFB_addr + (unsigned int)((kp & 1) * 4096 + 2048), (&SW_up), kp * 32, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 1) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W_gate), (kp * 4 + 1) * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192 + 4096, (&W_up), (kp * 4 + 1) * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 2) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W_gate), (kp * 4 + 2) * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192 + 4096, (&W_up), (kp * 4 + 2) * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            load_stage += 1;
                            if (load_stage == 3) { load_stage = 0; _phase_empty ^= 1; }
                            mbarrier_wait_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                            mbarrier_arrive_expect_tx(full_addr + (load_stage) * 8, 24576);
                            tma_2d_gmem2smem(A_addr + load_stage * 16384, (&X), (kp * 4 + 3) * 64, tile_m * 256, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192, (&W_gate), (kp * 4 + 3) * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(B_addr + load_stage * 8192 + 4096, (&W_up), (kp * 4 + 3) * 64, f_tile * 64, slot, full_addr + (load_stage) * 8);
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
            float g_scale = layer_gx[layer * 8 + 4] * layer_gw[layer * 8 + 4];
            float u_scale = layer_gx[layer * 8 + 5] * layer_gw[layer * 8 + 5];
            float q_g = layer_gx[layer * 8 + 6];
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int tile_1 = bid; tile_1 < total; tile_1 += num_bids) {
                int gm_1 = 8;
                int by_n_1 = 0;
                if (num_m_tiles <= 16) {
                    by_n_1 = 1;
                    gm_1 = 4;
                }
                int band_dim_1 = ((by_n_1 != 0) ? 272 : num_m_tiles);
                int other_1 = ((by_n_1 != 0) ? num_m_tiles : 272);
                int band_1 = tile_1 / (gm_1 * other_1);
                int rest_1 = tile_1 - band_1 * (gm_1 * other_1);
                int band_len_1 = ((band_dim_1 - band_1 * gm_1 < gm_1) ? band_dim_1 - band_1 * gm_1 : gm_1);
                int inner_1 = band_1 * gm_1 + rest_1 % band_len_1;
                int outer_1 = rest_1 / band_len_1;
                int tile_m_1 = ((by_n_1 != 0) ? outer_1 : inner_1);
                int f_tile_1 = ((by_n_1 != 0) ? inner_1 : outer_1);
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
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[8]), "=r"(b_frag[9]), "=r"(b_frag[10]), "=r"(b_frag[11])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((64 + warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (64 + warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[12]), "=r"(b_frag[13]), "=r"(b_frag[14]), "=r"(b_frag[15])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((64 + warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)((lane >> 3 & 1) * 16 ^ (64 + warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_4 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_4 = (_mma_sf_lane_4 >> 2);
                            uint32_t _mma_sf_addr_4 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + warp_n * 32 * 32 + sub * 2 * 4)) + _mma_sf_row_4 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[0]) : "r"(_mma_sf_addr_4) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_5 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_5 = (_mma_sf_lane_5 >> 2);
                            uint32_t _mma_sf_addr_5 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 32 + 8) * 32 + sub * 2 * 4)) + _mma_sf_row_5 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[1]) : "r"(_mma_sf_addr_5) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_6 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_6 = (_mma_sf_lane_6 >> 2);
                            uint32_t _mma_sf_addr_6 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 32 + 16) * 32 + sub * 2 * 4)) + _mma_sf_row_6 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[2]) : "r"(_mma_sf_addr_6) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_7 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_7 = (_mma_sf_lane_7 >> 2);
                            uint32_t _mma_sf_addr_7 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 32 + 24) * 32 + sub * 2 * 4)) + _mma_sf_row_7 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[3]) : "r"(_mma_sf_addr_7) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_8 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_8 = (_mma_sf_lane_8 >> 2);
                            uint32_t _mma_sf_addr_8 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32) * 32 + sub * 2 * 4)) + _mma_sf_row_8 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[4]) : "r"(_mma_sf_addr_8) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_9 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_9 = (_mma_sf_lane_9 >> 2);
                            uint32_t _mma_sf_addr_9 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32 + 8) * 32 + sub * 2 * 4)) + _mma_sf_row_9 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[5]) : "r"(_mma_sf_addr_9) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_10 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_10 = (_mma_sf_lane_10 >> 2);
                            uint32_t _mma_sf_addr_10 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32 + 16) * 32 + sub * 2 * 4)) + _mma_sf_row_10 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[6]) : "r"(_mma_sf_addr_10) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_11 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_11 = (_mma_sf_lane_11 >> 2);
                            uint32_t _mma_sf_addr_11 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32 + 24) * 32 + sub * 2 * 4)) + _mma_sf_row_11 * (uint32_t)32;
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
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[4]), "=r"(b_frag[5]), "=r"(b_frag[6]), "=r"(b_frag[7])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[8]), "=r"(b_frag[9]), "=r"(b_frag[10]), "=r"(b_frag[11])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((64 + warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (64 + warp_n * 32 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(b_frag[12]), "=r"(b_frag[13]), "=r"(b_frag[14]), "=r"(b_frag[15])
                            : "r"(B_addr + mma_stage * 8192 + (unsigned int)((64 + warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7)) * 64) + (unsigned int)(32 + (lane >> 3 & 1) * 16 ^ (64 + warp_n * 32 + 16 + (lane >> 4 & 1) * 8 + (lane & 7) >> 1 & 3) << 4))
                            : "memory");
                        {
                            uint32_t _mma_sf_lane_16 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_16 = (_mma_sf_lane_16 >> 2);
                            uint32_t _mma_sf_addr_16 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + warp_n * 32 * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_16 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[0]) : "r"(_mma_sf_addr_16) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_17 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_17 = (_mma_sf_lane_17 >> 2);
                            uint32_t _mma_sf_addr_17 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 32 + 8) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_17 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[1]) : "r"(_mma_sf_addr_17) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_18 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_18 = (_mma_sf_lane_18 >> 2);
                            uint32_t _mma_sf_addr_18 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 32 + 16) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_18 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[2]) : "r"(_mma_sf_addr_18) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_19 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_19 = (_mma_sf_lane_19 >> 2);
                            uint32_t _mma_sf_addr_19 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (warp_n * 32 + 24) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_19 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[3]) : "r"(_mma_sf_addr_19) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_20 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_20 = (_mma_sf_lane_20 >> 2);
                            uint32_t _mma_sf_addr_20 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_20 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[4]) : "r"(_mma_sf_addr_20) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_21 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_21 = (_mma_sf_lane_21 >> 2);
                            uint32_t _mma_sf_addr_21 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32 + 8) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_21 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[5]) : "r"(_mma_sf_addr_21) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_22 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_22 = (_mma_sf_lane_22 >> 2);
                            uint32_t _mma_sf_addr_22 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32 + 16) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_22 * (uint32_t)32;
                            asm volatile("ld.shared::cta.b32 %0, [%1];" : "=r"(sfb[6]) : "r"(_mma_sf_addr_22) : "memory");
                        }
                        {
                            uint32_t _mma_sf_lane_23 = ((uint32_t)threadIdx.x) & 31u;
                            uint32_t _mma_sf_row_23 = (_mma_sf_lane_23 >> 2);
                            uint32_t _mma_sf_addr_23 = (uint32_t)(SFB_addr + (unsigned int)((kp_1 & 1) * 4096 + (64 + warp_n * 32 + 24) * 32 + (sub * 2 + 1) * 4)) + _mma_sf_row_23 * (uint32_t)32;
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
                alignas(8) float gv[8];
                alignas(8) float uv[8];
                alignas(8) unsigned int hw[4];
                alignas(8) float qv[8];
                alignas(8) unsigned int qw[1];
                int row0 = tile_m_1 * 256 + warp_m * 64 + (lane >> 2);
                int quad = lane & -4;
                int feature0 = f_tile_1 * 64 + warp_n * 32;
                float q_den;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_den) : "f"(q_g), "f"(6.0f));
                gv[0] = mul_f32_rn_noftz(accum[0], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[16], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[1], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[17], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[4], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[20], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[5], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[21], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[8], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[24], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[9], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[25], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[12], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[28], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[13], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[29], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_25;
                asm("neg.f32 %0, %1;" : "=f"(_neg_25) : "f"(gv[0]));
                float _exp_24 = expf(_neg_25);
                float den_0;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_0) : "f"(_exp_24), "f"(1.0f));
                float _rcp_26 = __frcp_rn(den_0);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_26);
                float _neg_28;
                asm("neg.f32 %0, %1;" : "=f"(_neg_28) : "f"(gv[1]));
                float _exp_27 = expf(_neg_28);
                float den_1;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_1) : "f"(_exp_27), "f"(1.0f));
                float _rcp_29 = __frcp_rn(den_1);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_29);
                float _neg_31;
                asm("neg.f32 %0, %1;" : "=f"(_neg_31) : "f"(gv[2]));
                float _exp_30 = expf(_neg_31);
                float den_2;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_2) : "f"(_exp_30), "f"(1.0f));
                float _rcp_32 = __frcp_rn(den_2);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_32);
                float _neg_34;
                asm("neg.f32 %0, %1;" : "=f"(_neg_34) : "f"(gv[3]));
                float _exp_33 = expf(_neg_34);
                float den_3;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_3) : "f"(_exp_33), "f"(1.0f));
                float _rcp_35 = __frcp_rn(den_3);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_35);
                float _neg_37;
                asm("neg.f32 %0, %1;" : "=f"(_neg_37) : "f"(gv[4]));
                float _exp_36 = expf(_neg_37);
                float den_4;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_4) : "f"(_exp_36), "f"(1.0f));
                float _rcp_38 = __frcp_rn(den_4);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_38);
                float _neg_40;
                asm("neg.f32 %0, %1;" : "=f"(_neg_40) : "f"(gv[5]));
                float _exp_39 = expf(_neg_40);
                float den_5;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_5) : "f"(_exp_39), "f"(1.0f));
                float _rcp_41 = __frcp_rn(den_5);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_41);
                float _neg_43;
                asm("neg.f32 %0, %1;" : "=f"(_neg_43) : "f"(gv[6]));
                float _exp_42 = expf(_neg_43);
                float den_6;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_6) : "f"(_exp_42), "f"(1.0f));
                float _rcp_44 = __frcp_rn(den_6);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_44);
                float _neg_46;
                asm("neg.f32 %0, %1;" : "=f"(_neg_46) : "f"(gv[7]));
                float _exp_45 = expf(_neg_46);
                float den_7;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_7) : "f"(_exp_45), "f"(1.0f));
                float _rcp_47 = __frcp_rn(den_7);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_47);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_0 = row0;
                float q_amax_0 = 0.0f;
                float _abs_48;
                asm("abs.f32 %0, %1;" : "=f"(_abs_48) : "f"(gv[0]));
                q_amax_0 = max_noftz(q_amax_0, _abs_48);
                float _abs_49;
                asm("abs.f32 %0, %1;" : "=f"(_abs_49) : "f"(gv[1]));
                q_amax_0 = max_noftz(q_amax_0, _abs_49);
                float _abs_50;
                asm("abs.f32 %0, %1;" : "=f"(_abs_50) : "f"(gv[2]));
                q_amax_0 = max_noftz(q_amax_0, _abs_50);
                float _abs_51;
                asm("abs.f32 %0, %1;" : "=f"(_abs_51) : "f"(gv[3]));
                q_amax_0 = max_noftz(q_amax_0, _abs_51);
                float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, q_amax_0, 1);
                q_amax_0 = max_noftz(q_amax_0, _shfl_xor_sync_52);
                float _shfl_xor_sync_53 = __shfl_xor_sync(0xFFFFFFFF, q_amax_0, 2);
                q_amax_0 = max_noftz(q_amax_0, _shfl_xor_sync_53);
                float q_v_0 = __fdiv_rn(q_amax_0, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_54;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_54) : "f"(0.0f), "f"(q_v_0));
                unsigned int q_sf_byte_0 = (unsigned int)_cvt_satfinite_e4m3x2_f32_54 & 255;
                uint16_t _e4m3x2_decode_56 = (uint16_t)(q_sf_byte_0 & 0xFFu);
                uint32_t _f16x2_decode_56;
                float _fp8_e4m3_decode_55;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_56) : "h"(_e4m3x2_decode_56));
                uint16_t _f16_decode_56 = (uint16_t)_f16x2_decode_56;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_55) : "h"(_f16_decode_56));
                float q_scale_0;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_0) : "f"(_fp8_e4m3_decode_55), "f"(q_g));
                float _rcp_57 = __frcp_rn(q_scale_0);
                float q_rcp_0 = ((q_sf_byte_0 != 0) ? _rcp_57 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_0);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_0);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_0);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_0);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_0 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_0 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_0 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_0 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_0 < M) {
                    if ((lane & 3) == 0) {
                        int block_0 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_0 * 2176 + block_0 * 2)) = c0_0 & 255 | (c1_0 & 255) << 8 | (c2_0 & 255) << 16 | (c3_0 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_0 * 2176 + block_0 * 2 + 1)) = c0_0 >> 8 & 255 | (c1_0 >> 8 & 255) << 8 | (c2_0 >> 8 & 255) << 16 | (c3_0 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_0 * 1088 + block_0)) + (0)) = (unsigned char)(q_sf_byte_0);
                    }
                }
                float q_amax_1 = 0.0f;
                float _abs_58;
                asm("abs.f32 %0, %1;" : "=f"(_abs_58) : "f"(gv[4]));
                q_amax_1 = max_noftz(q_amax_1, _abs_58);
                float _abs_59;
                asm("abs.f32 %0, %1;" : "=f"(_abs_59) : "f"(gv[5]));
                q_amax_1 = max_noftz(q_amax_1, _abs_59);
                float _abs_60;
                asm("abs.f32 %0, %1;" : "=f"(_abs_60) : "f"(gv[6]));
                q_amax_1 = max_noftz(q_amax_1, _abs_60);
                float _abs_61;
                asm("abs.f32 %0, %1;" : "=f"(_abs_61) : "f"(gv[7]));
                q_amax_1 = max_noftz(q_amax_1, _abs_61);
                float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, q_amax_1, 1);
                q_amax_1 = max_noftz(q_amax_1, _shfl_xor_sync_62);
                float _shfl_xor_sync_63 = __shfl_xor_sync(0xFFFFFFFF, q_amax_1, 2);
                q_amax_1 = max_noftz(q_amax_1, _shfl_xor_sync_63);
                float q_v_1 = __fdiv_rn(q_amax_1, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_64;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_64) : "f"(0.0f), "f"(q_v_1));
                unsigned int q_sf_byte_1 = (unsigned int)_cvt_satfinite_e4m3x2_f32_64 & 255;
                uint16_t _e4m3x2_decode_66 = (uint16_t)(q_sf_byte_1 & 0xFFu);
                uint32_t _f16x2_decode_66;
                float _fp8_e4m3_decode_65;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_66) : "h"(_e4m3x2_decode_66));
                uint16_t _f16_decode_66 = (uint16_t)_f16x2_decode_66;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_65) : "h"(_f16_decode_66));
                float q_scale_1;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1) : "f"(_fp8_e4m3_decode_65), "f"(q_g));
                float _rcp_67 = __frcp_rn(q_scale_1);
                float q_rcp_1 = ((q_sf_byte_1 != 0) ? _rcp_67 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_1);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_1);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_1);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_1);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_1 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_1 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_1 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_1 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_0 < M) {
                    if ((lane & 3) == 0) {
                        int block_1 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_0 * 2176 + block_1 * 2)) = c0_1 & 255 | (c1_1 & 255) << 8 | (c2_1 & 255) << 16 | (c3_1 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_0 * 2176 + block_1 * 2 + 1)) = c0_1 >> 8 & 255 | (c1_1 >> 8 & 255) << 8 | (c2_1 >> 8 & 255) << 16 | (c3_1 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_0 * 1088 + block_1)) + (0)) = (unsigned char)(q_sf_byte_1);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[2], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[18], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[3], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[19], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[6], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[22], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[7], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[23], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[10], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[26], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[11], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[27], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[14], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[30], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[15], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[31], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_69;
                asm("neg.f32 %0, %1;" : "=f"(_neg_69) : "f"(gv[0]));
                float _exp_68 = expf(_neg_69);
                float den_8;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_8) : "f"(_exp_68), "f"(1.0f));
                float _rcp_70 = __frcp_rn(den_8);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_70);
                float _neg_72;
                asm("neg.f32 %0, %1;" : "=f"(_neg_72) : "f"(gv[1]));
                float _exp_71 = expf(_neg_72);
                float den_9;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_9) : "f"(_exp_71), "f"(1.0f));
                float _rcp_73 = __frcp_rn(den_9);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_73);
                float _neg_75;
                asm("neg.f32 %0, %1;" : "=f"(_neg_75) : "f"(gv[2]));
                float _exp_74 = expf(_neg_75);
                float den_10;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_10) : "f"(_exp_74), "f"(1.0f));
                float _rcp_76 = __frcp_rn(den_10);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_76);
                float _neg_78;
                asm("neg.f32 %0, %1;" : "=f"(_neg_78) : "f"(gv[3]));
                float _exp_77 = expf(_neg_78);
                float den_11;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_11) : "f"(_exp_77), "f"(1.0f));
                float _rcp_79 = __frcp_rn(den_11);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_79);
                float _neg_81;
                asm("neg.f32 %0, %1;" : "=f"(_neg_81) : "f"(gv[4]));
                float _exp_80 = expf(_neg_81);
                float den_12;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_12) : "f"(_exp_80), "f"(1.0f));
                float _rcp_82 = __frcp_rn(den_12);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_82);
                float _neg_84;
                asm("neg.f32 %0, %1;" : "=f"(_neg_84) : "f"(gv[5]));
                float _exp_83 = expf(_neg_84);
                float den_13;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_13) : "f"(_exp_83), "f"(1.0f));
                float _rcp_85 = __frcp_rn(den_13);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_85);
                float _neg_87;
                asm("neg.f32 %0, %1;" : "=f"(_neg_87) : "f"(gv[6]));
                float _exp_86 = expf(_neg_87);
                float den_14;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_14) : "f"(_exp_86), "f"(1.0f));
                float _rcp_88 = __frcp_rn(den_14);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_88);
                float _neg_90;
                asm("neg.f32 %0, %1;" : "=f"(_neg_90) : "f"(gv[7]));
                float _exp_89 = expf(_neg_90);
                float den_15;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_15) : "f"(_exp_89), "f"(1.0f));
                float _rcp_91 = __frcp_rn(den_15);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_91);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_1 = row0 + 8;
                float q_amax_2 = 0.0f;
                float _abs_92;
                asm("abs.f32 %0, %1;" : "=f"(_abs_92) : "f"(gv[0]));
                q_amax_2 = max_noftz(q_amax_2, _abs_92);
                float _abs_93;
                asm("abs.f32 %0, %1;" : "=f"(_abs_93) : "f"(gv[1]));
                q_amax_2 = max_noftz(q_amax_2, _abs_93);
                float _abs_94;
                asm("abs.f32 %0, %1;" : "=f"(_abs_94) : "f"(gv[2]));
                q_amax_2 = max_noftz(q_amax_2, _abs_94);
                float _abs_95;
                asm("abs.f32 %0, %1;" : "=f"(_abs_95) : "f"(gv[3]));
                q_amax_2 = max_noftz(q_amax_2, _abs_95);
                float _shfl_xor_sync_96 = __shfl_xor_sync(0xFFFFFFFF, q_amax_2, 1);
                q_amax_2 = max_noftz(q_amax_2, _shfl_xor_sync_96);
                float _shfl_xor_sync_97 = __shfl_xor_sync(0xFFFFFFFF, q_amax_2, 2);
                q_amax_2 = max_noftz(q_amax_2, _shfl_xor_sync_97);
                float q_v_2 = __fdiv_rn(q_amax_2, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_98;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_98) : "f"(0.0f), "f"(q_v_2));
                unsigned int q_sf_byte_2 = (unsigned int)_cvt_satfinite_e4m3x2_f32_98 & 255;
                uint16_t _e4m3x2_decode_100 = (uint16_t)(q_sf_byte_2 & 0xFFu);
                uint32_t _f16x2_decode_100;
                float _fp8_e4m3_decode_99;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_100) : "h"(_e4m3x2_decode_100));
                uint16_t _f16_decode_100 = (uint16_t)_f16x2_decode_100;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_99) : "h"(_f16_decode_100));
                float q_scale_2;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2) : "f"(_fp8_e4m3_decode_99), "f"(q_g));
                float _rcp_101 = __frcp_rn(q_scale_2);
                float q_rcp_2 = ((q_sf_byte_2 != 0) ? _rcp_101 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_2);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_2);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_2);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_2);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_2 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_2 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_2 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_2 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_1 < M) {
                    if ((lane & 3) == 0) {
                        int block_2 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_1 * 2176 + block_2 * 2)) = c0_2 & 255 | (c1_2 & 255) << 8 | (c2_2 & 255) << 16 | (c3_2 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_1 * 2176 + block_2 * 2 + 1)) = c0_2 >> 8 & 255 | (c1_2 >> 8 & 255) << 8 | (c2_2 >> 8 & 255) << 16 | (c3_2 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_1 * 1088 + block_2)) + (0)) = (unsigned char)(q_sf_byte_2);
                    }
                }
                float q_amax_3 = 0.0f;
                float _abs_102;
                asm("abs.f32 %0, %1;" : "=f"(_abs_102) : "f"(gv[4]));
                q_amax_3 = max_noftz(q_amax_3, _abs_102);
                float _abs_103;
                asm("abs.f32 %0, %1;" : "=f"(_abs_103) : "f"(gv[5]));
                q_amax_3 = max_noftz(q_amax_3, _abs_103);
                float _abs_104;
                asm("abs.f32 %0, %1;" : "=f"(_abs_104) : "f"(gv[6]));
                q_amax_3 = max_noftz(q_amax_3, _abs_104);
                float _abs_105;
                asm("abs.f32 %0, %1;" : "=f"(_abs_105) : "f"(gv[7]));
                q_amax_3 = max_noftz(q_amax_3, _abs_105);
                float _shfl_xor_sync_106 = __shfl_xor_sync(0xFFFFFFFF, q_amax_3, 1);
                q_amax_3 = max_noftz(q_amax_3, _shfl_xor_sync_106);
                float _shfl_xor_sync_107 = __shfl_xor_sync(0xFFFFFFFF, q_amax_3, 2);
                q_amax_3 = max_noftz(q_amax_3, _shfl_xor_sync_107);
                float q_v_3 = __fdiv_rn(q_amax_3, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_108;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_108) : "f"(0.0f), "f"(q_v_3));
                unsigned int q_sf_byte_3 = (unsigned int)_cvt_satfinite_e4m3x2_f32_108 & 255;
                uint16_t _e4m3x2_decode_110 = (uint16_t)(q_sf_byte_3 & 0xFFu);
                uint32_t _f16x2_decode_110;
                float _fp8_e4m3_decode_109;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_110) : "h"(_e4m3x2_decode_110));
                uint16_t _f16_decode_110 = (uint16_t)_f16x2_decode_110;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_109) : "h"(_f16_decode_110));
                float q_scale_3;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3) : "f"(_fp8_e4m3_decode_109), "f"(q_g));
                float _rcp_111 = __frcp_rn(q_scale_3);
                float q_rcp_3 = ((q_sf_byte_3 != 0) ? _rcp_111 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_3);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_3);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_3);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_3);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_3 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_3 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_3 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_3 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_1 < M) {
                    if ((lane & 3) == 0) {
                        int block_3 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_1 * 2176 + block_3 * 2)) = c0_3 & 255 | (c1_3 & 255) << 8 | (c2_3 & 255) << 16 | (c3_3 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_1 * 2176 + block_3 * 2 + 1)) = c0_3 >> 8 & 255 | (c1_3 >> 8 & 255) << 8 | (c2_3 >> 8 & 255) << 16 | (c3_3 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_1 * 1088 + block_3)) + (0)) = (unsigned char)(q_sf_byte_3);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[32], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[48], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[33], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[49], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[36], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[52], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[37], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[53], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[40], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[56], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[41], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[57], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[44], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[60], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[45], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[61], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_113;
                asm("neg.f32 %0, %1;" : "=f"(_neg_113) : "f"(gv[0]));
                float _exp_112 = expf(_neg_113);
                float den_16;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_16) : "f"(_exp_112), "f"(1.0f));
                float _rcp_114 = __frcp_rn(den_16);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_114);
                float _neg_116;
                asm("neg.f32 %0, %1;" : "=f"(_neg_116) : "f"(gv[1]));
                float _exp_115 = expf(_neg_116);
                float den_17;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_17) : "f"(_exp_115), "f"(1.0f));
                float _rcp_117 = __frcp_rn(den_17);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_117);
                float _neg_119;
                asm("neg.f32 %0, %1;" : "=f"(_neg_119) : "f"(gv[2]));
                float _exp_118 = expf(_neg_119);
                float den_18;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_18) : "f"(_exp_118), "f"(1.0f));
                float _rcp_120 = __frcp_rn(den_18);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_120);
                float _neg_122;
                asm("neg.f32 %0, %1;" : "=f"(_neg_122) : "f"(gv[3]));
                float _exp_121 = expf(_neg_122);
                float den_19;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_19) : "f"(_exp_121), "f"(1.0f));
                float _rcp_123 = __frcp_rn(den_19);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_123);
                float _neg_125;
                asm("neg.f32 %0, %1;" : "=f"(_neg_125) : "f"(gv[4]));
                float _exp_124 = expf(_neg_125);
                float den_20;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_20) : "f"(_exp_124), "f"(1.0f));
                float _rcp_126 = __frcp_rn(den_20);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_126);
                float _neg_128;
                asm("neg.f32 %0, %1;" : "=f"(_neg_128) : "f"(gv[5]));
                float _exp_127 = expf(_neg_128);
                float den_21;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_21) : "f"(_exp_127), "f"(1.0f));
                float _rcp_129 = __frcp_rn(den_21);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_129);
                float _neg_131;
                asm("neg.f32 %0, %1;" : "=f"(_neg_131) : "f"(gv[6]));
                float _exp_130 = expf(_neg_131);
                float den_22;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_22) : "f"(_exp_130), "f"(1.0f));
                float _rcp_132 = __frcp_rn(den_22);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_132);
                float _neg_134;
                asm("neg.f32 %0, %1;" : "=f"(_neg_134) : "f"(gv[7]));
                float _exp_133 = expf(_neg_134);
                float den_23;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_23) : "f"(_exp_133), "f"(1.0f));
                float _rcp_135 = __frcp_rn(den_23);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_135);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_2 = row0 + 16;
                float q_amax_4 = 0.0f;
                float _abs_136;
                asm("abs.f32 %0, %1;" : "=f"(_abs_136) : "f"(gv[0]));
                q_amax_4 = max_noftz(q_amax_4, _abs_136);
                float _abs_137;
                asm("abs.f32 %0, %1;" : "=f"(_abs_137) : "f"(gv[1]));
                q_amax_4 = max_noftz(q_amax_4, _abs_137);
                float _abs_138;
                asm("abs.f32 %0, %1;" : "=f"(_abs_138) : "f"(gv[2]));
                q_amax_4 = max_noftz(q_amax_4, _abs_138);
                float _abs_139;
                asm("abs.f32 %0, %1;" : "=f"(_abs_139) : "f"(gv[3]));
                q_amax_4 = max_noftz(q_amax_4, _abs_139);
                float _shfl_xor_sync_140 = __shfl_xor_sync(0xFFFFFFFF, q_amax_4, 1);
                q_amax_4 = max_noftz(q_amax_4, _shfl_xor_sync_140);
                float _shfl_xor_sync_141 = __shfl_xor_sync(0xFFFFFFFF, q_amax_4, 2);
                q_amax_4 = max_noftz(q_amax_4, _shfl_xor_sync_141);
                float q_v_4 = __fdiv_rn(q_amax_4, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_142;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_142) : "f"(0.0f), "f"(q_v_4));
                unsigned int q_sf_byte_4 = (unsigned int)_cvt_satfinite_e4m3x2_f32_142 & 255;
                uint16_t _e4m3x2_decode_144 = (uint16_t)(q_sf_byte_4 & 0xFFu);
                uint32_t _f16x2_decode_144;
                float _fp8_e4m3_decode_143;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_144) : "h"(_e4m3x2_decode_144));
                uint16_t _f16_decode_144 = (uint16_t)_f16x2_decode_144;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_143) : "h"(_f16_decode_144));
                float q_scale_4;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_4) : "f"(_fp8_e4m3_decode_143), "f"(q_g));
                float _rcp_145 = __frcp_rn(q_scale_4);
                float q_rcp_4 = ((q_sf_byte_4 != 0) ? _rcp_145 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_4);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_4);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_4);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_4);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_4 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_4 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_4 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_4 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_2 < M) {
                    if ((lane & 3) == 0) {
                        int block_4 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_2 * 2176 + block_4 * 2)) = c0_4 & 255 | (c1_4 & 255) << 8 | (c2_4 & 255) << 16 | (c3_4 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_2 * 2176 + block_4 * 2 + 1)) = c0_4 >> 8 & 255 | (c1_4 >> 8 & 255) << 8 | (c2_4 >> 8 & 255) << 16 | (c3_4 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_2 * 1088 + block_4)) + (0)) = (unsigned char)(q_sf_byte_4);
                    }
                }
                float q_amax_5 = 0.0f;
                float _abs_146;
                asm("abs.f32 %0, %1;" : "=f"(_abs_146) : "f"(gv[4]));
                q_amax_5 = max_noftz(q_amax_5, _abs_146);
                float _abs_147;
                asm("abs.f32 %0, %1;" : "=f"(_abs_147) : "f"(gv[5]));
                q_amax_5 = max_noftz(q_amax_5, _abs_147);
                float _abs_148;
                asm("abs.f32 %0, %1;" : "=f"(_abs_148) : "f"(gv[6]));
                q_amax_5 = max_noftz(q_amax_5, _abs_148);
                float _abs_149;
                asm("abs.f32 %0, %1;" : "=f"(_abs_149) : "f"(gv[7]));
                q_amax_5 = max_noftz(q_amax_5, _abs_149);
                float _shfl_xor_sync_150 = __shfl_xor_sync(0xFFFFFFFF, q_amax_5, 1);
                q_amax_5 = max_noftz(q_amax_5, _shfl_xor_sync_150);
                float _shfl_xor_sync_151 = __shfl_xor_sync(0xFFFFFFFF, q_amax_5, 2);
                q_amax_5 = max_noftz(q_amax_5, _shfl_xor_sync_151);
                float q_v_5 = __fdiv_rn(q_amax_5, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_152;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_152) : "f"(0.0f), "f"(q_v_5));
                unsigned int q_sf_byte_5 = (unsigned int)_cvt_satfinite_e4m3x2_f32_152 & 255;
                uint16_t _e4m3x2_decode_154 = (uint16_t)(q_sf_byte_5 & 0xFFu);
                uint32_t _f16x2_decode_154;
                float _fp8_e4m3_decode_153;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_154) : "h"(_e4m3x2_decode_154));
                uint16_t _f16_decode_154 = (uint16_t)_f16x2_decode_154;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_153) : "h"(_f16_decode_154));
                float q_scale_5;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_5) : "f"(_fp8_e4m3_decode_153), "f"(q_g));
                float _rcp_155 = __frcp_rn(q_scale_5);
                float q_rcp_5 = ((q_sf_byte_5 != 0) ? _rcp_155 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_5);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_5);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_5);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_5);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_5 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_5 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_5 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_5 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_2 < M) {
                    if ((lane & 3) == 0) {
                        int block_5 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_2 * 2176 + block_5 * 2)) = c0_5 & 255 | (c1_5 & 255) << 8 | (c2_5 & 255) << 16 | (c3_5 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_2 * 2176 + block_5 * 2 + 1)) = c0_5 >> 8 & 255 | (c1_5 >> 8 & 255) << 8 | (c2_5 >> 8 & 255) << 16 | (c3_5 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_2 * 1088 + block_5)) + (0)) = (unsigned char)(q_sf_byte_5);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[34], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[50], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[35], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[51], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[38], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[54], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[39], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[55], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[42], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[58], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[43], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[59], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[46], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[62], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[47], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[63], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_157;
                asm("neg.f32 %0, %1;" : "=f"(_neg_157) : "f"(gv[0]));
                float _exp_156 = expf(_neg_157);
                float den_24;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_24) : "f"(_exp_156), "f"(1.0f));
                float _rcp_158 = __frcp_rn(den_24);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_158);
                float _neg_160;
                asm("neg.f32 %0, %1;" : "=f"(_neg_160) : "f"(gv[1]));
                float _exp_159 = expf(_neg_160);
                float den_25;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_25) : "f"(_exp_159), "f"(1.0f));
                float _rcp_161 = __frcp_rn(den_25);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_161);
                float _neg_163;
                asm("neg.f32 %0, %1;" : "=f"(_neg_163) : "f"(gv[2]));
                float _exp_162 = expf(_neg_163);
                float den_26;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_26) : "f"(_exp_162), "f"(1.0f));
                float _rcp_164 = __frcp_rn(den_26);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_164);
                float _neg_166;
                asm("neg.f32 %0, %1;" : "=f"(_neg_166) : "f"(gv[3]));
                float _exp_165 = expf(_neg_166);
                float den_27;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_27) : "f"(_exp_165), "f"(1.0f));
                float _rcp_167 = __frcp_rn(den_27);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_167);
                float _neg_169;
                asm("neg.f32 %0, %1;" : "=f"(_neg_169) : "f"(gv[4]));
                float _exp_168 = expf(_neg_169);
                float den_28;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_28) : "f"(_exp_168), "f"(1.0f));
                float _rcp_170 = __frcp_rn(den_28);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_170);
                float _neg_172;
                asm("neg.f32 %0, %1;" : "=f"(_neg_172) : "f"(gv[5]));
                float _exp_171 = expf(_neg_172);
                float den_29;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_29) : "f"(_exp_171), "f"(1.0f));
                float _rcp_173 = __frcp_rn(den_29);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_173);
                float _neg_175;
                asm("neg.f32 %0, %1;" : "=f"(_neg_175) : "f"(gv[6]));
                float _exp_174 = expf(_neg_175);
                float den_30;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_30) : "f"(_exp_174), "f"(1.0f));
                float _rcp_176 = __frcp_rn(den_30);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_176);
                float _neg_178;
                asm("neg.f32 %0, %1;" : "=f"(_neg_178) : "f"(gv[7]));
                float _exp_177 = expf(_neg_178);
                float den_31;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_31) : "f"(_exp_177), "f"(1.0f));
                float _rcp_179 = __frcp_rn(den_31);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_179);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_3 = row0 + 16 + 8;
                float q_amax_6 = 0.0f;
                float _abs_180;
                asm("abs.f32 %0, %1;" : "=f"(_abs_180) : "f"(gv[0]));
                q_amax_6 = max_noftz(q_amax_6, _abs_180);
                float _abs_181;
                asm("abs.f32 %0, %1;" : "=f"(_abs_181) : "f"(gv[1]));
                q_amax_6 = max_noftz(q_amax_6, _abs_181);
                float _abs_182;
                asm("abs.f32 %0, %1;" : "=f"(_abs_182) : "f"(gv[2]));
                q_amax_6 = max_noftz(q_amax_6, _abs_182);
                float _abs_183;
                asm("abs.f32 %0, %1;" : "=f"(_abs_183) : "f"(gv[3]));
                q_amax_6 = max_noftz(q_amax_6, _abs_183);
                float _shfl_xor_sync_184 = __shfl_xor_sync(0xFFFFFFFF, q_amax_6, 1);
                q_amax_6 = max_noftz(q_amax_6, _shfl_xor_sync_184);
                float _shfl_xor_sync_185 = __shfl_xor_sync(0xFFFFFFFF, q_amax_6, 2);
                q_amax_6 = max_noftz(q_amax_6, _shfl_xor_sync_185);
                float q_v_6 = __fdiv_rn(q_amax_6, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_186;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_186) : "f"(0.0f), "f"(q_v_6));
                unsigned int q_sf_byte_6 = (unsigned int)_cvt_satfinite_e4m3x2_f32_186 & 255;
                uint16_t _e4m3x2_decode_188 = (uint16_t)(q_sf_byte_6 & 0xFFu);
                uint32_t _f16x2_decode_188;
                float _fp8_e4m3_decode_187;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_188) : "h"(_e4m3x2_decode_188));
                uint16_t _f16_decode_188 = (uint16_t)_f16x2_decode_188;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_187) : "h"(_f16_decode_188));
                float q_scale_6;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_6) : "f"(_fp8_e4m3_decode_187), "f"(q_g));
                float _rcp_189 = __frcp_rn(q_scale_6);
                float q_rcp_6 = ((q_sf_byte_6 != 0) ? _rcp_189 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_6);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_6);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_6);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_6);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_6 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_6 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_6 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_6 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_3 < M) {
                    if ((lane & 3) == 0) {
                        int block_6 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_3 * 2176 + block_6 * 2)) = c0_6 & 255 | (c1_6 & 255) << 8 | (c2_6 & 255) << 16 | (c3_6 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_3 * 2176 + block_6 * 2 + 1)) = c0_6 >> 8 & 255 | (c1_6 >> 8 & 255) << 8 | (c2_6 >> 8 & 255) << 16 | (c3_6 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_3 * 1088 + block_6)) + (0)) = (unsigned char)(q_sf_byte_6);
                    }
                }
                float q_amax_7 = 0.0f;
                float _abs_190;
                asm("abs.f32 %0, %1;" : "=f"(_abs_190) : "f"(gv[4]));
                q_amax_7 = max_noftz(q_amax_7, _abs_190);
                float _abs_191;
                asm("abs.f32 %0, %1;" : "=f"(_abs_191) : "f"(gv[5]));
                q_amax_7 = max_noftz(q_amax_7, _abs_191);
                float _abs_192;
                asm("abs.f32 %0, %1;" : "=f"(_abs_192) : "f"(gv[6]));
                q_amax_7 = max_noftz(q_amax_7, _abs_192);
                float _abs_193;
                asm("abs.f32 %0, %1;" : "=f"(_abs_193) : "f"(gv[7]));
                q_amax_7 = max_noftz(q_amax_7, _abs_193);
                float _shfl_xor_sync_194 = __shfl_xor_sync(0xFFFFFFFF, q_amax_7, 1);
                q_amax_7 = max_noftz(q_amax_7, _shfl_xor_sync_194);
                float _shfl_xor_sync_195 = __shfl_xor_sync(0xFFFFFFFF, q_amax_7, 2);
                q_amax_7 = max_noftz(q_amax_7, _shfl_xor_sync_195);
                float q_v_7 = __fdiv_rn(q_amax_7, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_196;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_196) : "f"(0.0f), "f"(q_v_7));
                unsigned int q_sf_byte_7 = (unsigned int)_cvt_satfinite_e4m3x2_f32_196 & 255;
                uint16_t _e4m3x2_decode_198 = (uint16_t)(q_sf_byte_7 & 0xFFu);
                uint32_t _f16x2_decode_198;
                float _fp8_e4m3_decode_197;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_198) : "h"(_e4m3x2_decode_198));
                uint16_t _f16_decode_198 = (uint16_t)_f16x2_decode_198;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_197) : "h"(_f16_decode_198));
                float q_scale_7;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_7) : "f"(_fp8_e4m3_decode_197), "f"(q_g));
                float _rcp_199 = __frcp_rn(q_scale_7);
                float q_rcp_7 = ((q_sf_byte_7 != 0) ? _rcp_199 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_7);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_7);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_7);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_7);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_7 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_7 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_7 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_7 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_3 < M) {
                    if ((lane & 3) == 0) {
                        int block_7 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_3 * 2176 + block_7 * 2)) = c0_7 & 255 | (c1_7 & 255) << 8 | (c2_7 & 255) << 16 | (c3_7 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_3 * 2176 + block_7 * 2 + 1)) = c0_7 >> 8 & 255 | (c1_7 >> 8 & 255) << 8 | (c2_7 >> 8 & 255) << 16 | (c3_7 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_3 * 1088 + block_7)) + (0)) = (unsigned char)(q_sf_byte_7);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[64], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[80], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[65], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[81], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[68], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[84], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[69], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[85], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[72], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[88], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[73], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[89], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[76], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[92], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[77], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[93], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_201;
                asm("neg.f32 %0, %1;" : "=f"(_neg_201) : "f"(gv[0]));
                float _exp_200 = expf(_neg_201);
                float den_32;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_32) : "f"(_exp_200), "f"(1.0f));
                float _rcp_202 = __frcp_rn(den_32);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_202);
                float _neg_204;
                asm("neg.f32 %0, %1;" : "=f"(_neg_204) : "f"(gv[1]));
                float _exp_203 = expf(_neg_204);
                float den_33;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_33) : "f"(_exp_203), "f"(1.0f));
                float _rcp_205 = __frcp_rn(den_33);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_205);
                float _neg_207;
                asm("neg.f32 %0, %1;" : "=f"(_neg_207) : "f"(gv[2]));
                float _exp_206 = expf(_neg_207);
                float den_34;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_34) : "f"(_exp_206), "f"(1.0f));
                float _rcp_208 = __frcp_rn(den_34);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_208);
                float _neg_210;
                asm("neg.f32 %0, %1;" : "=f"(_neg_210) : "f"(gv[3]));
                float _exp_209 = expf(_neg_210);
                float den_35;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_35) : "f"(_exp_209), "f"(1.0f));
                float _rcp_211 = __frcp_rn(den_35);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_211);
                float _neg_213;
                asm("neg.f32 %0, %1;" : "=f"(_neg_213) : "f"(gv[4]));
                float _exp_212 = expf(_neg_213);
                float den_36;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_36) : "f"(_exp_212), "f"(1.0f));
                float _rcp_214 = __frcp_rn(den_36);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_214);
                float _neg_216;
                asm("neg.f32 %0, %1;" : "=f"(_neg_216) : "f"(gv[5]));
                float _exp_215 = expf(_neg_216);
                float den_37;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_37) : "f"(_exp_215), "f"(1.0f));
                float _rcp_217 = __frcp_rn(den_37);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_217);
                float _neg_219;
                asm("neg.f32 %0, %1;" : "=f"(_neg_219) : "f"(gv[6]));
                float _exp_218 = expf(_neg_219);
                float den_38;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_38) : "f"(_exp_218), "f"(1.0f));
                float _rcp_220 = __frcp_rn(den_38);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_220);
                float _neg_222;
                asm("neg.f32 %0, %1;" : "=f"(_neg_222) : "f"(gv[7]));
                float _exp_221 = expf(_neg_222);
                float den_39;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_39) : "f"(_exp_221), "f"(1.0f));
                float _rcp_223 = __frcp_rn(den_39);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_223);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_4 = row0 + 32;
                float q_amax_8 = 0.0f;
                float _abs_224;
                asm("abs.f32 %0, %1;" : "=f"(_abs_224) : "f"(gv[0]));
                q_amax_8 = max_noftz(q_amax_8, _abs_224);
                float _abs_225;
                asm("abs.f32 %0, %1;" : "=f"(_abs_225) : "f"(gv[1]));
                q_amax_8 = max_noftz(q_amax_8, _abs_225);
                float _abs_226;
                asm("abs.f32 %0, %1;" : "=f"(_abs_226) : "f"(gv[2]));
                q_amax_8 = max_noftz(q_amax_8, _abs_226);
                float _abs_227;
                asm("abs.f32 %0, %1;" : "=f"(_abs_227) : "f"(gv[3]));
                q_amax_8 = max_noftz(q_amax_8, _abs_227);
                float _shfl_xor_sync_228 = __shfl_xor_sync(0xFFFFFFFF, q_amax_8, 1);
                q_amax_8 = max_noftz(q_amax_8, _shfl_xor_sync_228);
                float _shfl_xor_sync_229 = __shfl_xor_sync(0xFFFFFFFF, q_amax_8, 2);
                q_amax_8 = max_noftz(q_amax_8, _shfl_xor_sync_229);
                float q_v_8 = __fdiv_rn(q_amax_8, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_230;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_230) : "f"(0.0f), "f"(q_v_8));
                unsigned int q_sf_byte_8 = (unsigned int)_cvt_satfinite_e4m3x2_f32_230 & 255;
                uint16_t _e4m3x2_decode_232 = (uint16_t)(q_sf_byte_8 & 0xFFu);
                uint32_t _f16x2_decode_232;
                float _fp8_e4m3_decode_231;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_232) : "h"(_e4m3x2_decode_232));
                uint16_t _f16_decode_232 = (uint16_t)_f16x2_decode_232;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_231) : "h"(_f16_decode_232));
                float q_scale_8;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_8) : "f"(_fp8_e4m3_decode_231), "f"(q_g));
                float _rcp_233 = __frcp_rn(q_scale_8);
                float q_rcp_8 = ((q_sf_byte_8 != 0) ? _rcp_233 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_8);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_8);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_8);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_8);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_8 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_8 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_8 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_8 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_4 < M) {
                    if ((lane & 3) == 0) {
                        int block_8 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_4 * 2176 + block_8 * 2)) = c0_8 & 255 | (c1_8 & 255) << 8 | (c2_8 & 255) << 16 | (c3_8 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_4 * 2176 + block_8 * 2 + 1)) = c0_8 >> 8 & 255 | (c1_8 >> 8 & 255) << 8 | (c2_8 >> 8 & 255) << 16 | (c3_8 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_4 * 1088 + block_8)) + (0)) = (unsigned char)(q_sf_byte_8);
                    }
                }
                float q_amax_9 = 0.0f;
                float _abs_234;
                asm("abs.f32 %0, %1;" : "=f"(_abs_234) : "f"(gv[4]));
                q_amax_9 = max_noftz(q_amax_9, _abs_234);
                float _abs_235;
                asm("abs.f32 %0, %1;" : "=f"(_abs_235) : "f"(gv[5]));
                q_amax_9 = max_noftz(q_amax_9, _abs_235);
                float _abs_236;
                asm("abs.f32 %0, %1;" : "=f"(_abs_236) : "f"(gv[6]));
                q_amax_9 = max_noftz(q_amax_9, _abs_236);
                float _abs_237;
                asm("abs.f32 %0, %1;" : "=f"(_abs_237) : "f"(gv[7]));
                q_amax_9 = max_noftz(q_amax_9, _abs_237);
                float _shfl_xor_sync_238 = __shfl_xor_sync(0xFFFFFFFF, q_amax_9, 1);
                q_amax_9 = max_noftz(q_amax_9, _shfl_xor_sync_238);
                float _shfl_xor_sync_239 = __shfl_xor_sync(0xFFFFFFFF, q_amax_9, 2);
                q_amax_9 = max_noftz(q_amax_9, _shfl_xor_sync_239);
                float q_v_9 = __fdiv_rn(q_amax_9, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_240;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_240) : "f"(0.0f), "f"(q_v_9));
                unsigned int q_sf_byte_9 = (unsigned int)_cvt_satfinite_e4m3x2_f32_240 & 255;
                uint16_t _e4m3x2_decode_242 = (uint16_t)(q_sf_byte_9 & 0xFFu);
                uint32_t _f16x2_decode_242;
                float _fp8_e4m3_decode_241;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_242) : "h"(_e4m3x2_decode_242));
                uint16_t _f16_decode_242 = (uint16_t)_f16x2_decode_242;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_241) : "h"(_f16_decode_242));
                float q_scale_9;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_9) : "f"(_fp8_e4m3_decode_241), "f"(q_g));
                float _rcp_243 = __frcp_rn(q_scale_9);
                float q_rcp_9 = ((q_sf_byte_9 != 0) ? _rcp_243 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_9);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_9);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_9);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_9);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_9 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_9 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_9 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_9 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_4 < M) {
                    if ((lane & 3) == 0) {
                        int block_9 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_4 * 2176 + block_9 * 2)) = c0_9 & 255 | (c1_9 & 255) << 8 | (c2_9 & 255) << 16 | (c3_9 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_4 * 2176 + block_9 * 2 + 1)) = c0_9 >> 8 & 255 | (c1_9 >> 8 & 255) << 8 | (c2_9 >> 8 & 255) << 16 | (c3_9 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_4 * 1088 + block_9)) + (0)) = (unsigned char)(q_sf_byte_9);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[66], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[82], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[67], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[83], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[70], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[86], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[71], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[87], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[74], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[90], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[75], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[91], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[78], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[94], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[79], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[95], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_245;
                asm("neg.f32 %0, %1;" : "=f"(_neg_245) : "f"(gv[0]));
                float _exp_244 = expf(_neg_245);
                float den_40;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_40) : "f"(_exp_244), "f"(1.0f));
                float _rcp_246 = __frcp_rn(den_40);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_246);
                float _neg_248;
                asm("neg.f32 %0, %1;" : "=f"(_neg_248) : "f"(gv[1]));
                float _exp_247 = expf(_neg_248);
                float den_41;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_41) : "f"(_exp_247), "f"(1.0f));
                float _rcp_249 = __frcp_rn(den_41);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_249);
                float _neg_251;
                asm("neg.f32 %0, %1;" : "=f"(_neg_251) : "f"(gv[2]));
                float _exp_250 = expf(_neg_251);
                float den_42;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_42) : "f"(_exp_250), "f"(1.0f));
                float _rcp_252 = __frcp_rn(den_42);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_252);
                float _neg_254;
                asm("neg.f32 %0, %1;" : "=f"(_neg_254) : "f"(gv[3]));
                float _exp_253 = expf(_neg_254);
                float den_43;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_43) : "f"(_exp_253), "f"(1.0f));
                float _rcp_255 = __frcp_rn(den_43);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_255);
                float _neg_257;
                asm("neg.f32 %0, %1;" : "=f"(_neg_257) : "f"(gv[4]));
                float _exp_256 = expf(_neg_257);
                float den_44;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_44) : "f"(_exp_256), "f"(1.0f));
                float _rcp_258 = __frcp_rn(den_44);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_258);
                float _neg_260;
                asm("neg.f32 %0, %1;" : "=f"(_neg_260) : "f"(gv[5]));
                float _exp_259 = expf(_neg_260);
                float den_45;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_45) : "f"(_exp_259), "f"(1.0f));
                float _rcp_261 = __frcp_rn(den_45);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_261);
                float _neg_263;
                asm("neg.f32 %0, %1;" : "=f"(_neg_263) : "f"(gv[6]));
                float _exp_262 = expf(_neg_263);
                float den_46;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_46) : "f"(_exp_262), "f"(1.0f));
                float _rcp_264 = __frcp_rn(den_46);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_264);
                float _neg_266;
                asm("neg.f32 %0, %1;" : "=f"(_neg_266) : "f"(gv[7]));
                float _exp_265 = expf(_neg_266);
                float den_47;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_47) : "f"(_exp_265), "f"(1.0f));
                float _rcp_267 = __frcp_rn(den_47);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_267);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_5 = row0 + 32 + 8;
                float q_amax_10 = 0.0f;
                float _abs_268;
                asm("abs.f32 %0, %1;" : "=f"(_abs_268) : "f"(gv[0]));
                q_amax_10 = max_noftz(q_amax_10, _abs_268);
                float _abs_269;
                asm("abs.f32 %0, %1;" : "=f"(_abs_269) : "f"(gv[1]));
                q_amax_10 = max_noftz(q_amax_10, _abs_269);
                float _abs_270;
                asm("abs.f32 %0, %1;" : "=f"(_abs_270) : "f"(gv[2]));
                q_amax_10 = max_noftz(q_amax_10, _abs_270);
                float _abs_271;
                asm("abs.f32 %0, %1;" : "=f"(_abs_271) : "f"(gv[3]));
                q_amax_10 = max_noftz(q_amax_10, _abs_271);
                float _shfl_xor_sync_272 = __shfl_xor_sync(0xFFFFFFFF, q_amax_10, 1);
                q_amax_10 = max_noftz(q_amax_10, _shfl_xor_sync_272);
                float _shfl_xor_sync_273 = __shfl_xor_sync(0xFFFFFFFF, q_amax_10, 2);
                q_amax_10 = max_noftz(q_amax_10, _shfl_xor_sync_273);
                float q_v_10 = __fdiv_rn(q_amax_10, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_274;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_274) : "f"(0.0f), "f"(q_v_10));
                unsigned int q_sf_byte_10 = (unsigned int)_cvt_satfinite_e4m3x2_f32_274 & 255;
                uint16_t _e4m3x2_decode_276 = (uint16_t)(q_sf_byte_10 & 0xFFu);
                uint32_t _f16x2_decode_276;
                float _fp8_e4m3_decode_275;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_276) : "h"(_e4m3x2_decode_276));
                uint16_t _f16_decode_276 = (uint16_t)_f16x2_decode_276;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_275) : "h"(_f16_decode_276));
                float q_scale_10;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_10) : "f"(_fp8_e4m3_decode_275), "f"(q_g));
                float _rcp_277 = __frcp_rn(q_scale_10);
                float q_rcp_10 = ((q_sf_byte_10 != 0) ? _rcp_277 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_10);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_10);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_10);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_10);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_10 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_10 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_10 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_10 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_5 < M) {
                    if ((lane & 3) == 0) {
                        int block_10 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_5 * 2176 + block_10 * 2)) = c0_10 & 255 | (c1_10 & 255) << 8 | (c2_10 & 255) << 16 | (c3_10 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_5 * 2176 + block_10 * 2 + 1)) = c0_10 >> 8 & 255 | (c1_10 >> 8 & 255) << 8 | (c2_10 >> 8 & 255) << 16 | (c3_10 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_5 * 1088 + block_10)) + (0)) = (unsigned char)(q_sf_byte_10);
                    }
                }
                float q_amax_11 = 0.0f;
                float _abs_278;
                asm("abs.f32 %0, %1;" : "=f"(_abs_278) : "f"(gv[4]));
                q_amax_11 = max_noftz(q_amax_11, _abs_278);
                float _abs_279;
                asm("abs.f32 %0, %1;" : "=f"(_abs_279) : "f"(gv[5]));
                q_amax_11 = max_noftz(q_amax_11, _abs_279);
                float _abs_280;
                asm("abs.f32 %0, %1;" : "=f"(_abs_280) : "f"(gv[6]));
                q_amax_11 = max_noftz(q_amax_11, _abs_280);
                float _abs_281;
                asm("abs.f32 %0, %1;" : "=f"(_abs_281) : "f"(gv[7]));
                q_amax_11 = max_noftz(q_amax_11, _abs_281);
                float _shfl_xor_sync_282 = __shfl_xor_sync(0xFFFFFFFF, q_amax_11, 1);
                q_amax_11 = max_noftz(q_amax_11, _shfl_xor_sync_282);
                float _shfl_xor_sync_283 = __shfl_xor_sync(0xFFFFFFFF, q_amax_11, 2);
                q_amax_11 = max_noftz(q_amax_11, _shfl_xor_sync_283);
                float q_v_11 = __fdiv_rn(q_amax_11, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_284;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_284) : "f"(0.0f), "f"(q_v_11));
                unsigned int q_sf_byte_11 = (unsigned int)_cvt_satfinite_e4m3x2_f32_284 & 255;
                uint16_t _e4m3x2_decode_286 = (uint16_t)(q_sf_byte_11 & 0xFFu);
                uint32_t _f16x2_decode_286;
                float _fp8_e4m3_decode_285;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_286) : "h"(_e4m3x2_decode_286));
                uint16_t _f16_decode_286 = (uint16_t)_f16x2_decode_286;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_285) : "h"(_f16_decode_286));
                float q_scale_11;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_11) : "f"(_fp8_e4m3_decode_285), "f"(q_g));
                float _rcp_287 = __frcp_rn(q_scale_11);
                float q_rcp_11 = ((q_sf_byte_11 != 0) ? _rcp_287 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_11);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_11);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_11);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_11);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_11 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_11 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_11 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_11 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_5 < M) {
                    if ((lane & 3) == 0) {
                        int block_11 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_5 * 2176 + block_11 * 2)) = c0_11 & 255 | (c1_11 & 255) << 8 | (c2_11 & 255) << 16 | (c3_11 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_5 * 2176 + block_11 * 2 + 1)) = c0_11 >> 8 & 255 | (c1_11 >> 8 & 255) << 8 | (c2_11 >> 8 & 255) << 16 | (c3_11 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_5 * 1088 + block_11)) + (0)) = (unsigned char)(q_sf_byte_11);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[96], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[112], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[97], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[113], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[100], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[116], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[101], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[117], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[104], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[120], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[105], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[121], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[108], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[124], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[109], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[125], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_289;
                asm("neg.f32 %0, %1;" : "=f"(_neg_289) : "f"(gv[0]));
                float _exp_288 = expf(_neg_289);
                float den_48;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_48) : "f"(_exp_288), "f"(1.0f));
                float _rcp_290 = __frcp_rn(den_48);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_290);
                float _neg_292;
                asm("neg.f32 %0, %1;" : "=f"(_neg_292) : "f"(gv[1]));
                float _exp_291 = expf(_neg_292);
                float den_49;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_49) : "f"(_exp_291), "f"(1.0f));
                float _rcp_293 = __frcp_rn(den_49);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_293);
                float _neg_295;
                asm("neg.f32 %0, %1;" : "=f"(_neg_295) : "f"(gv[2]));
                float _exp_294 = expf(_neg_295);
                float den_50;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_50) : "f"(_exp_294), "f"(1.0f));
                float _rcp_296 = __frcp_rn(den_50);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_296);
                float _neg_298;
                asm("neg.f32 %0, %1;" : "=f"(_neg_298) : "f"(gv[3]));
                float _exp_297 = expf(_neg_298);
                float den_51;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_51) : "f"(_exp_297), "f"(1.0f));
                float _rcp_299 = __frcp_rn(den_51);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_299);
                float _neg_301;
                asm("neg.f32 %0, %1;" : "=f"(_neg_301) : "f"(gv[4]));
                float _exp_300 = expf(_neg_301);
                float den_52;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_52) : "f"(_exp_300), "f"(1.0f));
                float _rcp_302 = __frcp_rn(den_52);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_302);
                float _neg_304;
                asm("neg.f32 %0, %1;" : "=f"(_neg_304) : "f"(gv[5]));
                float _exp_303 = expf(_neg_304);
                float den_53;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_53) : "f"(_exp_303), "f"(1.0f));
                float _rcp_305 = __frcp_rn(den_53);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_305);
                float _neg_307;
                asm("neg.f32 %0, %1;" : "=f"(_neg_307) : "f"(gv[6]));
                float _exp_306 = expf(_neg_307);
                float den_54;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_54) : "f"(_exp_306), "f"(1.0f));
                float _rcp_308 = __frcp_rn(den_54);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_308);
                float _neg_310;
                asm("neg.f32 %0, %1;" : "=f"(_neg_310) : "f"(gv[7]));
                float _exp_309 = expf(_neg_310);
                float den_55;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_55) : "f"(_exp_309), "f"(1.0f));
                float _rcp_311 = __frcp_rn(den_55);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_311);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_6 = row0 + 48;
                float q_amax_12 = 0.0f;
                float _abs_312;
                asm("abs.f32 %0, %1;" : "=f"(_abs_312) : "f"(gv[0]));
                q_amax_12 = max_noftz(q_amax_12, _abs_312);
                float _abs_313;
                asm("abs.f32 %0, %1;" : "=f"(_abs_313) : "f"(gv[1]));
                q_amax_12 = max_noftz(q_amax_12, _abs_313);
                float _abs_314;
                asm("abs.f32 %0, %1;" : "=f"(_abs_314) : "f"(gv[2]));
                q_amax_12 = max_noftz(q_amax_12, _abs_314);
                float _abs_315;
                asm("abs.f32 %0, %1;" : "=f"(_abs_315) : "f"(gv[3]));
                q_amax_12 = max_noftz(q_amax_12, _abs_315);
                float _shfl_xor_sync_316 = __shfl_xor_sync(0xFFFFFFFF, q_amax_12, 1);
                q_amax_12 = max_noftz(q_amax_12, _shfl_xor_sync_316);
                float _shfl_xor_sync_317 = __shfl_xor_sync(0xFFFFFFFF, q_amax_12, 2);
                q_amax_12 = max_noftz(q_amax_12, _shfl_xor_sync_317);
                float q_v_12 = __fdiv_rn(q_amax_12, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_318;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_318) : "f"(0.0f), "f"(q_v_12));
                unsigned int q_sf_byte_12 = (unsigned int)_cvt_satfinite_e4m3x2_f32_318 & 255;
                uint16_t _e4m3x2_decode_320 = (uint16_t)(q_sf_byte_12 & 0xFFu);
                uint32_t _f16x2_decode_320;
                float _fp8_e4m3_decode_319;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_320) : "h"(_e4m3x2_decode_320));
                uint16_t _f16_decode_320 = (uint16_t)_f16x2_decode_320;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_319) : "h"(_f16_decode_320));
                float q_scale_12;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_12) : "f"(_fp8_e4m3_decode_319), "f"(q_g));
                float _rcp_321 = __frcp_rn(q_scale_12);
                float q_rcp_12 = ((q_sf_byte_12 != 0) ? _rcp_321 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_12);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_12);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_12);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_12);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_12 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_12 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_12 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_12 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_6 < M) {
                    if ((lane & 3) == 0) {
                        int block_12 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_6 * 2176 + block_12 * 2)) = c0_12 & 255 | (c1_12 & 255) << 8 | (c2_12 & 255) << 16 | (c3_12 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_6 * 2176 + block_12 * 2 + 1)) = c0_12 >> 8 & 255 | (c1_12 >> 8 & 255) << 8 | (c2_12 >> 8 & 255) << 16 | (c3_12 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_6 * 1088 + block_12)) + (0)) = (unsigned char)(q_sf_byte_12);
                    }
                }
                float q_amax_13 = 0.0f;
                float _abs_322;
                asm("abs.f32 %0, %1;" : "=f"(_abs_322) : "f"(gv[4]));
                q_amax_13 = max_noftz(q_amax_13, _abs_322);
                float _abs_323;
                asm("abs.f32 %0, %1;" : "=f"(_abs_323) : "f"(gv[5]));
                q_amax_13 = max_noftz(q_amax_13, _abs_323);
                float _abs_324;
                asm("abs.f32 %0, %1;" : "=f"(_abs_324) : "f"(gv[6]));
                q_amax_13 = max_noftz(q_amax_13, _abs_324);
                float _abs_325;
                asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(gv[7]));
                q_amax_13 = max_noftz(q_amax_13, _abs_325);
                float _shfl_xor_sync_326 = __shfl_xor_sync(0xFFFFFFFF, q_amax_13, 1);
                q_amax_13 = max_noftz(q_amax_13, _shfl_xor_sync_326);
                float _shfl_xor_sync_327 = __shfl_xor_sync(0xFFFFFFFF, q_amax_13, 2);
                q_amax_13 = max_noftz(q_amax_13, _shfl_xor_sync_327);
                float q_v_13 = __fdiv_rn(q_amax_13, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_328;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_328) : "f"(0.0f), "f"(q_v_13));
                unsigned int q_sf_byte_13 = (unsigned int)_cvt_satfinite_e4m3x2_f32_328 & 255;
                uint16_t _e4m3x2_decode_330 = (uint16_t)(q_sf_byte_13 & 0xFFu);
                uint32_t _f16x2_decode_330;
                float _fp8_e4m3_decode_329;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_330) : "h"(_e4m3x2_decode_330));
                uint16_t _f16_decode_330 = (uint16_t)_f16x2_decode_330;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_329) : "h"(_f16_decode_330));
                float q_scale_13;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_13) : "f"(_fp8_e4m3_decode_329), "f"(q_g));
                float _rcp_331 = __frcp_rn(q_scale_13);
                float q_rcp_13 = ((q_sf_byte_13 != 0) ? _rcp_331 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_13);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_13);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_13);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_13);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_13 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_13 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_13 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_13 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_6 < M) {
                    if ((lane & 3) == 0) {
                        int block_13 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_6 * 2176 + block_13 * 2)) = c0_13 & 255 | (c1_13 & 255) << 8 | (c2_13 & 255) << 16 | (c3_13 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_6 * 2176 + block_13 * 2 + 1)) = c0_13 >> 8 & 255 | (c1_13 >> 8 & 255) << 8 | (c2_13 >> 8 & 255) << 16 | (c3_13 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_6 * 1088 + block_13)) + (0)) = (unsigned char)(q_sf_byte_13);
                    }
                }
                gv[0] = mul_f32_rn_noftz(accum[98], g_scale);
                uv[0] = mul_f32_rn_noftz(accum[114], u_scale);
                gv[1] = mul_f32_rn_noftz(accum[99], g_scale);
                uv[1] = mul_f32_rn_noftz(accum[115], u_scale);
                gv[2] = mul_f32_rn_noftz(accum[102], g_scale);
                uv[2] = mul_f32_rn_noftz(accum[118], u_scale);
                gv[3] = mul_f32_rn_noftz(accum[103], g_scale);
                uv[3] = mul_f32_rn_noftz(accum[119], u_scale);
                gv[4] = mul_f32_rn_noftz(accum[106], g_scale);
                uv[4] = mul_f32_rn_noftz(accum[122], u_scale);
                gv[5] = mul_f32_rn_noftz(accum[107], g_scale);
                uv[5] = mul_f32_rn_noftz(accum[123], u_scale);
                gv[6] = mul_f32_rn_noftz(accum[110], g_scale);
                uv[6] = mul_f32_rn_noftz(accum[126], u_scale);
                gv[7] = mul_f32_rn_noftz(accum[111], g_scale);
                uv[7] = mul_f32_rn_noftz(accum[127], u_scale);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(uv[_lp*2 + 0], uv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "r"(hw[_pair]));
                }
                float _neg_333;
                asm("neg.f32 %0, %1;" : "=f"(_neg_333) : "f"(gv[0]));
                float _exp_332 = expf(_neg_333);
                float den_56;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_56) : "f"(_exp_332), "f"(1.0f));
                float _rcp_334 = __frcp_rn(den_56);
                gv[0] = mul_f32_rn_noftz(gv[0], _rcp_334);
                float _neg_336;
                asm("neg.f32 %0, %1;" : "=f"(_neg_336) : "f"(gv[1]));
                float _exp_335 = expf(_neg_336);
                float den_57;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_57) : "f"(_exp_335), "f"(1.0f));
                float _rcp_337 = __frcp_rn(den_57);
                gv[1] = mul_f32_rn_noftz(gv[1], _rcp_337);
                float _neg_339;
                asm("neg.f32 %0, %1;" : "=f"(_neg_339) : "f"(gv[2]));
                float _exp_338 = expf(_neg_339);
                float den_58;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_58) : "f"(_exp_338), "f"(1.0f));
                float _rcp_340 = __frcp_rn(den_58);
                gv[2] = mul_f32_rn_noftz(gv[2], _rcp_340);
                float _neg_342;
                asm("neg.f32 %0, %1;" : "=f"(_neg_342) : "f"(gv[3]));
                float _exp_341 = expf(_neg_342);
                float den_59;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_59) : "f"(_exp_341), "f"(1.0f));
                float _rcp_343 = __frcp_rn(den_59);
                gv[3] = mul_f32_rn_noftz(gv[3], _rcp_343);
                float _neg_345;
                asm("neg.f32 %0, %1;" : "=f"(_neg_345) : "f"(gv[4]));
                float _exp_344 = expf(_neg_345);
                float den_60;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_60) : "f"(_exp_344), "f"(1.0f));
                float _rcp_346 = __frcp_rn(den_60);
                gv[4] = mul_f32_rn_noftz(gv[4], _rcp_346);
                float _neg_348;
                asm("neg.f32 %0, %1;" : "=f"(_neg_348) : "f"(gv[5]));
                float _exp_347 = expf(_neg_348);
                float den_61;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_61) : "f"(_exp_347), "f"(1.0f));
                float _rcp_349 = __frcp_rn(den_61);
                gv[5] = mul_f32_rn_noftz(gv[5], _rcp_349);
                float _neg_351;
                asm("neg.f32 %0, %1;" : "=f"(_neg_351) : "f"(gv[6]));
                float _exp_350 = expf(_neg_351);
                float den_62;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_62) : "f"(_exp_350), "f"(1.0f));
                float _rcp_352 = __frcp_rn(den_62);
                gv[6] = mul_f32_rn_noftz(gv[6], _rcp_352);
                float _neg_354;
                asm("neg.f32 %0, %1;" : "=f"(_neg_354) : "f"(gv[7]));
                float _exp_353 = expf(_neg_354);
                float den_63;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_63) : "f"(_exp_353), "f"(1.0f));
                float _rcp_355 = __frcp_rn(den_63);
                gv[7] = mul_f32_rn_noftz(gv[7], _rcp_355);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                #pragma unroll
                for (int _lp = 0; _lp < 4; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    hw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(hw[_pair]));
                }
                int row_7 = row0 + 48 + 8;
                float q_amax_14 = 0.0f;
                float _abs_356;
                asm("abs.f32 %0, %1;" : "=f"(_abs_356) : "f"(gv[0]));
                q_amax_14 = max_noftz(q_amax_14, _abs_356);
                float _abs_357;
                asm("abs.f32 %0, %1;" : "=f"(_abs_357) : "f"(gv[1]));
                q_amax_14 = max_noftz(q_amax_14, _abs_357);
                float _abs_358;
                asm("abs.f32 %0, %1;" : "=f"(_abs_358) : "f"(gv[2]));
                q_amax_14 = max_noftz(q_amax_14, _abs_358);
                float _abs_359;
                asm("abs.f32 %0, %1;" : "=f"(_abs_359) : "f"(gv[3]));
                q_amax_14 = max_noftz(q_amax_14, _abs_359);
                float _shfl_xor_sync_360 = __shfl_xor_sync(0xFFFFFFFF, q_amax_14, 1);
                q_amax_14 = max_noftz(q_amax_14, _shfl_xor_sync_360);
                float _shfl_xor_sync_361 = __shfl_xor_sync(0xFFFFFFFF, q_amax_14, 2);
                q_amax_14 = max_noftz(q_amax_14, _shfl_xor_sync_361);
                float q_v_14 = __fdiv_rn(q_amax_14, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_362;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_362) : "f"(0.0f), "f"(q_v_14));
                unsigned int q_sf_byte_14 = (unsigned int)_cvt_satfinite_e4m3x2_f32_362 & 255;
                uint16_t _e4m3x2_decode_364 = (uint16_t)(q_sf_byte_14 & 0xFFu);
                uint32_t _f16x2_decode_364;
                float _fp8_e4m3_decode_363;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_364) : "h"(_e4m3x2_decode_364));
                uint16_t _f16_decode_364 = (uint16_t)_f16x2_decode_364;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_363) : "h"(_f16_decode_364));
                float q_scale_14;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_14) : "f"(_fp8_e4m3_decode_363), "f"(q_g));
                float _rcp_365 = __frcp_rn(q_scale_14);
                float q_rcp_14 = ((q_sf_byte_14 != 0) ? _rcp_365 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[0], q_rcp_14);
                qv[1] = mul_f32_rn_noftz(gv[1], q_rcp_14);
                qv[2] = mul_f32_rn_noftz(gv[2], q_rcp_14);
                qv[3] = mul_f32_rn_noftz(gv[3], q_rcp_14);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_14 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_14 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_14 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_14 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_7 < M) {
                    if ((lane & 3) == 0) {
                        int block_14 = feature0 / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_7 * 2176 + block_14 * 2)) = c0_14 & 255 | (c1_14 & 255) << 8 | (c2_14 & 255) << 16 | (c3_14 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_7 * 2176 + block_14 * 2 + 1)) = c0_14 >> 8 & 255 | (c1_14 >> 8 & 255) << 8 | (c2_14 >> 8 & 255) << 16 | (c3_14 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_7 * 1088 + block_14)) + (0)) = (unsigned char)(q_sf_byte_14);
                    }
                }
                float q_amax_15 = 0.0f;
                float _abs_366;
                asm("abs.f32 %0, %1;" : "=f"(_abs_366) : "f"(gv[4]));
                q_amax_15 = max_noftz(q_amax_15, _abs_366);
                float _abs_367;
                asm("abs.f32 %0, %1;" : "=f"(_abs_367) : "f"(gv[5]));
                q_amax_15 = max_noftz(q_amax_15, _abs_367);
                float _abs_368;
                asm("abs.f32 %0, %1;" : "=f"(_abs_368) : "f"(gv[6]));
                q_amax_15 = max_noftz(q_amax_15, _abs_368);
                float _abs_369;
                asm("abs.f32 %0, %1;" : "=f"(_abs_369) : "f"(gv[7]));
                q_amax_15 = max_noftz(q_amax_15, _abs_369);
                float _shfl_xor_sync_370 = __shfl_xor_sync(0xFFFFFFFF, q_amax_15, 1);
                q_amax_15 = max_noftz(q_amax_15, _shfl_xor_sync_370);
                float _shfl_xor_sync_371 = __shfl_xor_sync(0xFFFFFFFF, q_amax_15, 2);
                q_amax_15 = max_noftz(q_amax_15, _shfl_xor_sync_371);
                float q_v_15 = __fdiv_rn(q_amax_15, q_den);
                uint16_t _cvt_satfinite_e4m3x2_f32_372;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_cvt_satfinite_e4m3x2_f32_372) : "f"(0.0f), "f"(q_v_15));
                unsigned int q_sf_byte_15 = (unsigned int)_cvt_satfinite_e4m3x2_f32_372 & 255;
                uint16_t _e4m3x2_decode_374 = (uint16_t)(q_sf_byte_15 & 0xFFu);
                uint32_t _f16x2_decode_374;
                float _fp8_e4m3_decode_373;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_374) : "h"(_e4m3x2_decode_374));
                uint16_t _f16_decode_374 = (uint16_t)_f16x2_decode_374;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_373) : "h"(_f16_decode_374));
                float q_scale_15;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_15) : "f"(_fp8_e4m3_decode_373), "f"(q_g));
                float _rcp_375 = __frcp_rn(q_scale_15);
                float q_rcp_15 = ((q_sf_byte_15 != 0) ? _rcp_375 : 0.0f);
                qv[0] = mul_f32_rn_noftz(gv[4], q_rcp_15);
                qv[1] = mul_f32_rn_noftz(gv[5], q_rcp_15);
                qv[2] = mul_f32_rn_noftz(gv[6], q_rcp_15);
                qv[3] = mul_f32_rn_noftz(gv[7], q_rcp_15);
                qv[4] = 0.0f;
                qv[5] = 0.0f;
                qv[6] = 0.0f;
                qv[7] = 0.0f;
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(qw[0]) : "f"(qv[0]), "f"(qv[1]), "f"(qv[2]), "f"(qv[3]), "f"(qv[4]), "f"(qv[5]), "f"(qv[6]), "f"(qv[7]));
                unsigned int c0_15 = __shfl_sync(0xFFFFFFFF, qw[0], quad);
                unsigned int c1_15 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 1);
                unsigned int c2_15 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 2);
                unsigned int c3_15 = __shfl_sync(0xFFFFFFFF, qw[0], quad + 3);
                if (row_7 < M) {
                    if ((lane & 3) == 0) {
                        int block_15 = (feature0 + 16) / 16;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_7 * 2176 + block_15 * 2)) = c0_15 & 255 | (c1_15 & 255) << 8 | (c2_15 & 255) << 16 | (c3_15 & 255) << 24;
                        *(reinterpret_cast<unsigned int*>(packed) + (row_7 * 2176 + block_15 * 2 + 1)) = c0_15 >> 8 & 255 | (c1_15 >> 8 & 255) << 8 | (c2_15 >> 8 & 255) << 16 | (c3_15 >> 8 & 255) << 24;
                        *(reinterpret_cast<unsigned char*>(sf + (row_7 * 1088 + block_15)) + (0)) = (unsigned char)(q_sf_byte_15);
                    }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
