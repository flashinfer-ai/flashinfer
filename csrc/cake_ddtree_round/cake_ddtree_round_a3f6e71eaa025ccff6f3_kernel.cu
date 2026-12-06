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



__device__ __forceinline__ void mbarrier_wait_cluster_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT_CLUSTER_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
        " P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni DONE_CLUSTER_HINT;\n\t"
        "bra.uni LAB_WAIT_CLUSTER_HINT;\n\t"
        "DONE_CLUSTER_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
}



__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_bs_cta2_leader(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader, p;\n\t"
        "setp.ne.b32 leader, %7, 0;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "@leader tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr), "r"(enable_input_d), "r"(leader) : "memory");
}


__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x3FFFFULL) >> 4ULL;
}


union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};


__device__ __forceinline__ void elect_commit_cg2_multicast(int mbar_addr, uint16_t cta_mask) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::2.mbarrier::arrive::one"
        ".shared::cluster.multicast::cluster.b64 [%0], %1;\n\t"
        "}\n"
        :: "r"(mbar_addr), "h"(cta_mask) : "memory");
}







__device__ __forceinline__ uint64_t make_sf_cp_desc_lo_sbo128(int lo) {
    const int SBO = 128;
    return (uint64_t)(uint32_t)lo
         | (desc_encode(SBO) << 32ULL)
         | (1ULL << 46ULL);
}



__device__ __forceinline__ void tcgen05_cp_32x128b_warpx4_cta2_leader(
    int taddr, uint64_t s_desc, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "setp.ne.b32 leader, %2, 0;\n\t"
        "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t"
        "}\n"
        :: "r"(taddr), "l"(s_desc), "r"(leader) : "memory");
}





__device__ __forceinline__ void tcgen05_commit_cg2_multicast_leader(
    int mbar_addr, uint16_t cta_mask, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "setp.ne.b32 leader, %2, 0;\n\t"
        "@leader tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n\t"
        "}\n"
        :: "r"(mbar_addr), "h"(cta_mask), "r"(leader) : "memory");
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_ddtree_round_a3f6e71eaa025ccff6f3(const __grid_constant__ CUtensorMap W, uint8_t* __restrict__ SW, const __grid_constant__ CUtensorMap X, uint8_t* __restrict__ SX, __half* __restrict__ y, float* __restrict__ g_x, float* __restrict__ g_w, int M)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 40)
    #define acc_full_addr (mbar_base + 80)
    #define acc_empty_addr (mbar_base + 88)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 96);
    uint8_t* W_stage = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int W_addr = smem + 1024;
    uint8_t* X_stage = reinterpret_cast<uint8_t*>(smem_raw + 82944);
    const int X_addr = smem + 82944;
    uint8_t* SW_stage = reinterpret_cast<uint8_t*>(smem_raw + 164864);
    const int SW_addr = smem + 164864;
    uint8_t* SX_stage = reinterpret_cast<uint8_t*>(smem_raw + 175104);
    const int SX_addr = smem + 175104;
    uint8_t* _rsw = reinterpret_cast<uint8_t*>(smem_raw + 195584);
    const int RSW_addr = smem + 195584;
    uint8_t* _rsx = reinterpret_cast<uint8_t*>(smem_raw + 203776);
    const int RSX_addr = smem + 203776;

    // Mbarrier init (12 barriers at smem_raw[0..96))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 5 barriers, init_count=5
            mbarrier_init(smem + 0, 5);
            mbarrier_init(smem + 8, 5);
            mbarrier_init(smem + 16, 5);
            mbarrier_init(smem + 24, 5);
            mbarrier_init(smem + 32, 5);
            // empty: 5 barriers, init_count=1
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // --- pipeline 'acc_pipe' ---
            // acc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            // acc_empty: 1 barriers, init_count=8
            mbarrier_init(smem + 88, 8);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    int v = cta_rank & 1;
    int first = (int)cluster_id;
    int step = (int)num_clusters;
    int m_tiles = (M + 255) / 256;
    int tiles = m_tiles * 48;

    const unsigned int taddr = 0;
    const unsigned int tmem_acc = taddr;
    const unsigned int tmem_sfa = taddr + 256;
    const unsigned int tmem_sfb = taddr + 336;

    // ---- Role: producer ----
    if (warp == 0) {
        { // producer_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int load_stage = 0;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int tile = first; tile < tiles; tile += step) {
                int group = tile / 384;
                int group_m_tiles = ((8) < (m_tiles - group * 8) ? (8) : (m_tiles - group * 8));
                int n_tile = (tile - group * 384) / group_m_tiles;
                int m_tile = tile - group * 384 - n_tile * group_m_tiles + group * 8;
                #pragma unroll 1
                for (int kt = 0; kt < 20; kt++) {
                    mbarrier_wait_cluster_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                    if (elect_sync()) {
                        if (v == 0) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        }
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(W_addr + load_stage * 16384), "l"((&W)), "r"(kt * 128), "r"(n_tile * 256 + v * 128),
                               "r"(((full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(X_addr + load_stage * 16384), "l"((&X)), "r"(kt * 128), "r"(m_tile * 256 + v * 128),
                               "r"(((full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                    }
                    load_stage += 1;
                    if (load_stage == 5) { load_stage = 0; _phase_empty ^= 1; }
                }
            }
            #pragma unroll
            for (int _tail = 0; _tail < 5; _tail++) {
                mbarrier_wait_cluster_hint(empty_addr + (load_stage) * 8, _phase_empty, 10000000);
                load_stage += 1;
                if (load_stage == 5) { load_stage = 0; _phase_empty ^= 1; }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 1) {
        { // mma_main
            unsigned int mma_stage = 0;
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            int _tmem_alloc_hold = smem + 96;
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_alloc_hold), "r"(512) : "memory");
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
            unsigned int _phase_acc_empty = 1;
            unsigned int _phase_full = 0;
            if (v == 0) {
                #pragma unroll 1
                for (int tile_1 = first; tile_1 < tiles; tile_1 += step) {
                    mbarrier_wait_cluster_hint(acc_empty_addr, _phase_acc_empty, 10000000);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int kt_1 = 0; kt_1 < 20; kt_1++) {
                        mbarrier_wait_cluster_hint(full_addr + (mma_stage) * 8, _phase_full, 10000000);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int sfa_col = (int)mma_stage * 16;
                        int sfb_col = (int)mma_stage * 32;
                        int init_flag = ((kt_1 == 0) ? 1 : 0);
                        uint32_t _elected_0 = elect_sync();
                        tcgen05_cp_32x128b_warpx4_cta2_leader(tmem_sfa + mma_stage * 16, make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 128)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfa + mma_stage * 16 + 4), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 128 + 32)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfa + mma_stage * 16 + 8), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 128 + 64)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfa + mma_stage * 16 + 12), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 128 + 96)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader(tmem_sfb + mma_stage * 32, make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 4), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 32)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 8), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 64)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 12), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 96)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 16), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 128)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 20), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 160)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 24), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 192)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 28), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 256 + 224)), _elected_0);
                        int _smem_desc_lo_1 = (((W_addr) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_2 = (((X_addr) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_1) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_2) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + sfa_col + 0, tmem_sfb + sfb_col + 0, ((init_flag) ? 0 : 1), _elected_0);
                        }
                        int _smem_desc_lo_3 = (((W_addr + 32) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_4 = (((X_addr + 32) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_3) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_4) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + (sfa_col + 4) + 0, tmem_sfb + (sfb_col + 8) + 0, 1, _elected_0);
                        }
                        int _smem_desc_lo_5 = (((W_addr + 64) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_6 = (((X_addr + 64) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_5) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_6) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + (sfa_col + 8) + 0, tmem_sfb + (sfb_col + 16) + 0, 1, _elected_0);
                        }
                        int _smem_desc_lo_7 = (((W_addr + 96) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_8 = (((X_addr + 96) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_7) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_8) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + (sfa_col + 12) + 0, tmem_sfb + (sfb_col + 24) + 0, 1, _elected_0);
                        }
                        tcgen05_commit_cg2_multicast_leader(empty_addr + (mma_stage) * 8, (uint16_t)(3), _elected_0);
                        mma_stage += 1;
                        if (mma_stage == 5) { mma_stage = 0; _phase_full ^= 1; }
                    }
                    elect_commit_cg2_multicast(acc_full_addr, (uint16_t)(3));
                    _phase_acc_empty ^= 1;
                }
                mbarrier_wait_cluster_hint(acc_empty_addr, _phase_acc_empty, 10000000);
                _phase_acc_empty ^= 1;
            }
        }
    }
    // ---- Role: sw_warp ----
    if (warp == 2) {
        { // sw_warp_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int sw_stage = 0;
            alignas(8) unsigned int sw_regs[64];
            if (first < tiles) {
                int group_1 = first / 384;
                int group_m_tiles_1 = ((8) < (m_tiles - group_1 * 8) ? (8) : (m_tiles - group_1 * 8));
                int n_tile_1 = (first - group_1 * 384) / group_m_tiles_1;
                int q = lane % 4;
                int r_0 = lane / 4;
                int _min_0 = ((n_tile_1 * 256 + v * 128 + r_0) < (0) ? (n_tile_1 * 256 + v * 128 + r_0) : (0));
                int row_0 = ((0) ? _min_0 : n_tile_1 * 256 + v * 128 + r_0);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_0 * 64 + (q ^ r_0 >> 1 & 3) * 16)), "l"(SW + (row_0 * 320 + q * 16)));
                int r_1 = 8 + lane / 4;
                int _min_1 = ((n_tile_1 * 256 + v * 128 + r_1) < (0) ? (n_tile_1 * 256 + v * 128 + r_1) : (0));
                int row_1 = ((0) ? _min_1 : n_tile_1 * 256 + v * 128 + r_1);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_1 * 64 + (q ^ r_1 >> 1 & 3) * 16)), "l"(SW + (row_1 * 320 + q * 16)));
                int r_2 = 16 + lane / 4;
                int _min_2 = ((n_tile_1 * 256 + v * 128 + r_2) < (0) ? (n_tile_1 * 256 + v * 128 + r_2) : (0));
                int row_2 = ((0) ? _min_2 : n_tile_1 * 256 + v * 128 + r_2);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_2 * 64 + (q ^ r_2 >> 1 & 3) * 16)), "l"(SW + (row_2 * 320 + q * 16)));
                int r_3 = 24 + lane / 4;
                int _min_3 = ((n_tile_1 * 256 + v * 128 + r_3) < (0) ? (n_tile_1 * 256 + v * 128 + r_3) : (0));
                int row_3 = ((0) ? _min_3 : n_tile_1 * 256 + v * 128 + r_3);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_3 * 64 + (q ^ r_3 >> 1 & 3) * 16)), "l"(SW + (row_3 * 320 + q * 16)));
                int r_4 = 32 + lane / 4;
                int _min_4 = ((n_tile_1 * 256 + v * 128 + r_4) < (0) ? (n_tile_1 * 256 + v * 128 + r_4) : (0));
                int row_4 = ((0) ? _min_4 : n_tile_1 * 256 + v * 128 + r_4);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_4 * 64 + (q ^ r_4 >> 1 & 3) * 16)), "l"(SW + (row_4 * 320 + q * 16)));
                int r_5 = 40 + lane / 4;
                int _min_5 = ((n_tile_1 * 256 + v * 128 + r_5) < (0) ? (n_tile_1 * 256 + v * 128 + r_5) : (0));
                int row_5 = ((0) ? _min_5 : n_tile_1 * 256 + v * 128 + r_5);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_5 * 64 + (q ^ r_5 >> 1 & 3) * 16)), "l"(SW + (row_5 * 320 + q * 16)));
                int r_6 = 48 + lane / 4;
                int _min_6 = ((n_tile_1 * 256 + v * 128 + r_6) < (0) ? (n_tile_1 * 256 + v * 128 + r_6) : (0));
                int row_6 = ((0) ? _min_6 : n_tile_1 * 256 + v * 128 + r_6);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_6 * 64 + (q ^ r_6 >> 1 & 3) * 16)), "l"(SW + (row_6 * 320 + q * 16)));
                int r_7 = 56 + lane / 4;
                int _min_7 = ((n_tile_1 * 256 + v * 128 + r_7) < (0) ? (n_tile_1 * 256 + v * 128 + r_7) : (0));
                int row_7 = ((0) ? _min_7 : n_tile_1 * 256 + v * 128 + r_7);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_7 * 64 + (q ^ r_7 >> 1 & 3) * 16)), "l"(SW + (row_7 * 320 + q * 16)));
                int r_8 = 64 + lane / 4;
                int _min_8 = ((n_tile_1 * 256 + v * 128 + r_8) < (0) ? (n_tile_1 * 256 + v * 128 + r_8) : (0));
                int row_8 = ((0) ? _min_8 : n_tile_1 * 256 + v * 128 + r_8);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_8 * 64 + (q ^ r_8 >> 1 & 3) * 16)), "l"(SW + (row_8 * 320 + q * 16)));
                int r_9 = 72 + lane / 4;
                int _min_9 = ((n_tile_1 * 256 + v * 128 + r_9) < (0) ? (n_tile_1 * 256 + v * 128 + r_9) : (0));
                int row_9 = ((0) ? _min_9 : n_tile_1 * 256 + v * 128 + r_9);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_9 * 64 + (q ^ r_9 >> 1 & 3) * 16)), "l"(SW + (row_9 * 320 + q * 16)));
                int r_10 = 80 + lane / 4;
                int _min_10 = ((n_tile_1 * 256 + v * 128 + r_10) < (0) ? (n_tile_1 * 256 + v * 128 + r_10) : (0));
                int row_10 = ((0) ? _min_10 : n_tile_1 * 256 + v * 128 + r_10);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_10 * 64 + (q ^ r_10 >> 1 & 3) * 16)), "l"(SW + (row_10 * 320 + q * 16)));
                int r_11 = 88 + lane / 4;
                int _min_11 = ((n_tile_1 * 256 + v * 128 + r_11) < (0) ? (n_tile_1 * 256 + v * 128 + r_11) : (0));
                int row_11 = ((0) ? _min_11 : n_tile_1 * 256 + v * 128 + r_11);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_11 * 64 + (q ^ r_11 >> 1 & 3) * 16)), "l"(SW + (row_11 * 320 + q * 16)));
                int r_12 = 96 + lane / 4;
                int _min_12 = ((n_tile_1 * 256 + v * 128 + r_12) < (0) ? (n_tile_1 * 256 + v * 128 + r_12) : (0));
                int row_12 = ((0) ? _min_12 : n_tile_1 * 256 + v * 128 + r_12);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_12 * 64 + (q ^ r_12 >> 1 & 3) * 16)), "l"(SW + (row_12 * 320 + q * 16)));
                int r_13 = 104 + lane / 4;
                int _min_13 = ((n_tile_1 * 256 + v * 128 + r_13) < (0) ? (n_tile_1 * 256 + v * 128 + r_13) : (0));
                int row_13 = ((0) ? _min_13 : n_tile_1 * 256 + v * 128 + r_13);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_13 * 64 + (q ^ r_13 >> 1 & 3) * 16)), "l"(SW + (row_13 * 320 + q * 16)));
                int r_14 = 112 + lane / 4;
                int _min_14 = ((n_tile_1 * 256 + v * 128 + r_14) < (0) ? (n_tile_1 * 256 + v * 128 + r_14) : (0));
                int row_14 = ((0) ? _min_14 : n_tile_1 * 256 + v * 128 + r_14);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_14 * 64 + (q ^ r_14 >> 1 & 3) * 16)), "l"(SW + (row_14 * 320 + q * 16)));
                int r_15 = 120 + lane / 4;
                int _min_15 = ((n_tile_1 * 256 + v * 128 + r_15) < (0) ? (n_tile_1 * 256 + v * 128 + r_15) : (0));
                int row_15 = ((0) ? _min_15 : n_tile_1 * 256 + v * 128 + r_15);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSW_addr + (unsigned int)(r_15 * 64 + (q ^ r_15 >> 1 & 3) * 16)), "l"(SW + (row_15 * 320 + q * 16)));
                asm volatile("cp.async.commit_group;");
            }
            unsigned int _phase_empty_1 = 1;
            #pragma unroll 1
            for (int tile_2 = first; tile_2 < tiles; tile_2 += step) {
                int group_2 = tile_2 / 384;
                int group_m_tiles_2 = ((8) < (m_tiles - group_2 * 8) ? (8) : (m_tiles - group_2 * 8));
                int n_tile_2 = (tile_2 - group_2 * 384) / group_m_tiles_2;
                #pragma unroll 1
                for (int kt0 = 0; kt0 < 20; kt0 += 4) {
                    asm volatile("cp.async.wait_group 0;");
                    __syncwarp();
                    int r_16 = lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(0) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(4) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(8) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(12) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 3) * 16)));
                    int r_17 = 32 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(16) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(20) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(24) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(28) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 3) * 16)));
                    int r_18 = 64 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[32])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(32) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[36])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(36) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[40])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(40) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[44])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(44) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 3) * 16)));
                    int r_19 = 96 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[48])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(48) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[52])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(52) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[56])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(56) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[60])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(60) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 3) * 16)));
                    __syncwarp();
                    if (kt0 + 4 < 20) {
                        int q_1 = lane % 4;
                        int r_20 = lane / 4;
                        int _min_16 = ((n_tile_2 * 256 + v * 128 + r_20) < (0) ? (n_tile_2 * 256 + v * 128 + r_20) : (0));
                        int row_16 = ((0) ? _min_16 : n_tile_2 * 256 + v * 128 + r_20);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_20 * 64 + (q_1 ^ r_20 >> 1 & 3) * 16)), "l"(SW + (row_16 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_21 = 8 + lane / 4;
                        int _min_17 = ((n_tile_2 * 256 + v * 128 + r_21) < (0) ? (n_tile_2 * 256 + v * 128 + r_21) : (0));
                        int row_17 = ((0) ? _min_17 : n_tile_2 * 256 + v * 128 + r_21);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_21 * 64 + (q_1 ^ r_21 >> 1 & 3) * 16)), "l"(SW + (row_17 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_22 = 16 + lane / 4;
                        int _min_18 = ((n_tile_2 * 256 + v * 128 + r_22) < (0) ? (n_tile_2 * 256 + v * 128 + r_22) : (0));
                        int row_18 = ((0) ? _min_18 : n_tile_2 * 256 + v * 128 + r_22);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_22 * 64 + (q_1 ^ r_22 >> 1 & 3) * 16)), "l"(SW + (row_18 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_23 = 24 + lane / 4;
                        int _min_19 = ((n_tile_2 * 256 + v * 128 + r_23) < (0) ? (n_tile_2 * 256 + v * 128 + r_23) : (0));
                        int row_19 = ((0) ? _min_19 : n_tile_2 * 256 + v * 128 + r_23);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_23 * 64 + (q_1 ^ r_23 >> 1 & 3) * 16)), "l"(SW + (row_19 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_24 = 32 + lane / 4;
                        int _min_20 = ((n_tile_2 * 256 + v * 128 + r_24) < (0) ? (n_tile_2 * 256 + v * 128 + r_24) : (0));
                        int row_20 = ((0) ? _min_20 : n_tile_2 * 256 + v * 128 + r_24);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_24 * 64 + (q_1 ^ r_24 >> 1 & 3) * 16)), "l"(SW + (row_20 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_25 = 40 + lane / 4;
                        int _min_21 = ((n_tile_2 * 256 + v * 128 + r_25) < (0) ? (n_tile_2 * 256 + v * 128 + r_25) : (0));
                        int row_21 = ((0) ? _min_21 : n_tile_2 * 256 + v * 128 + r_25);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_25 * 64 + (q_1 ^ r_25 >> 1 & 3) * 16)), "l"(SW + (row_21 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_26 = 48 + lane / 4;
                        int _min_22 = ((n_tile_2 * 256 + v * 128 + r_26) < (0) ? (n_tile_2 * 256 + v * 128 + r_26) : (0));
                        int row_22 = ((0) ? _min_22 : n_tile_2 * 256 + v * 128 + r_26);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_26 * 64 + (q_1 ^ r_26 >> 1 & 3) * 16)), "l"(SW + (row_22 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_27 = 56 + lane / 4;
                        int _min_23 = ((n_tile_2 * 256 + v * 128 + r_27) < (0) ? (n_tile_2 * 256 + v * 128 + r_27) : (0));
                        int row_23 = ((0) ? _min_23 : n_tile_2 * 256 + v * 128 + r_27);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_27 * 64 + (q_1 ^ r_27 >> 1 & 3) * 16)), "l"(SW + (row_23 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_28 = 64 + lane / 4;
                        int _min_24 = ((n_tile_2 * 256 + v * 128 + r_28) < (0) ? (n_tile_2 * 256 + v * 128 + r_28) : (0));
                        int row_24 = ((0) ? _min_24 : n_tile_2 * 256 + v * 128 + r_28);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_28 * 64 + (q_1 ^ r_28 >> 1 & 3) * 16)), "l"(SW + (row_24 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_29 = 72 + lane / 4;
                        int _min_25 = ((n_tile_2 * 256 + v * 128 + r_29) < (0) ? (n_tile_2 * 256 + v * 128 + r_29) : (0));
                        int row_25 = ((0) ? _min_25 : n_tile_2 * 256 + v * 128 + r_29);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_29 * 64 + (q_1 ^ r_29 >> 1 & 3) * 16)), "l"(SW + (row_25 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_30 = 80 + lane / 4;
                        int _min_26 = ((n_tile_2 * 256 + v * 128 + r_30) < (0) ? (n_tile_2 * 256 + v * 128 + r_30) : (0));
                        int row_26 = ((0) ? _min_26 : n_tile_2 * 256 + v * 128 + r_30);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_30 * 64 + (q_1 ^ r_30 >> 1 & 3) * 16)), "l"(SW + (row_26 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_31 = 88 + lane / 4;
                        int _min_27 = ((n_tile_2 * 256 + v * 128 + r_31) < (0) ? (n_tile_2 * 256 + v * 128 + r_31) : (0));
                        int row_27 = ((0) ? _min_27 : n_tile_2 * 256 + v * 128 + r_31);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_31 * 64 + (q_1 ^ r_31 >> 1 & 3) * 16)), "l"(SW + (row_27 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_32 = 96 + lane / 4;
                        int _min_28 = ((n_tile_2 * 256 + v * 128 + r_32) < (0) ? (n_tile_2 * 256 + v * 128 + r_32) : (0));
                        int row_28 = ((0) ? _min_28 : n_tile_2 * 256 + v * 128 + r_32);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_32 * 64 + (q_1 ^ r_32 >> 1 & 3) * 16)), "l"(SW + (row_28 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_33 = 104 + lane / 4;
                        int _min_29 = ((n_tile_2 * 256 + v * 128 + r_33) < (0) ? (n_tile_2 * 256 + v * 128 + r_33) : (0));
                        int row_29 = ((0) ? _min_29 : n_tile_2 * 256 + v * 128 + r_33);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_33 * 64 + (q_1 ^ r_33 >> 1 & 3) * 16)), "l"(SW + (row_29 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_34 = 112 + lane / 4;
                        int _min_30 = ((n_tile_2 * 256 + v * 128 + r_34) < (0) ? (n_tile_2 * 256 + v * 128 + r_34) : (0));
                        int row_30 = ((0) ? _min_30 : n_tile_2 * 256 + v * 128 + r_34);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_34 * 64 + (q_1 ^ r_34 >> 1 & 3) * 16)), "l"(SW + (row_30 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_35 = 120 + lane / 4;
                        int _min_31 = ((n_tile_2 * 256 + v * 128 + r_35) < (0) ? (n_tile_2 * 256 + v * 128 + r_35) : (0));
                        int row_31 = ((0) ? _min_31 : n_tile_2 * 256 + v * 128 + r_35);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_35 * 64 + (q_1 ^ r_35 >> 1 & 3) * 16)), "l"(SW + (row_31 * 320 + (kt0 + 4 + q_1) * 16)));
                        asm volatile("cp.async.commit_group;");
                    } else if (tile_2 + step < tiles) {
                        int group_0 = (tile_2 + step) / 384;
                        int group_m_tiles_0 = ((8) < (m_tiles - group_0 * 8) ? (8) : (m_tiles - group_0 * 8));
                        int n_tile_0 = (tile_2 + step - group_0 * 384) / group_m_tiles_0;
                        int q_2 = lane % 4;
                        int r_36 = lane / 4;
                        int _min_32 = ((n_tile_0 * 256 + v * 128 + r_36) < (0) ? (n_tile_0 * 256 + v * 128 + r_36) : (0));
                        int row_32 = ((0) ? _min_32 : n_tile_0 * 256 + v * 128 + r_36);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_36 * 64 + (q_2 ^ r_36 >> 1 & 3) * 16)), "l"(SW + (row_32 * 320 + q_2 * 16)));
                        int r_37 = 8 + lane / 4;
                        int _min_33 = ((n_tile_0 * 256 + v * 128 + r_37) < (0) ? (n_tile_0 * 256 + v * 128 + r_37) : (0));
                        int row_33 = ((0) ? _min_33 : n_tile_0 * 256 + v * 128 + r_37);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_37 * 64 + (q_2 ^ r_37 >> 1 & 3) * 16)), "l"(SW + (row_33 * 320 + q_2 * 16)));
                        int r_38 = 16 + lane / 4;
                        int _min_34 = ((n_tile_0 * 256 + v * 128 + r_38) < (0) ? (n_tile_0 * 256 + v * 128 + r_38) : (0));
                        int row_34 = ((0) ? _min_34 : n_tile_0 * 256 + v * 128 + r_38);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_38 * 64 + (q_2 ^ r_38 >> 1 & 3) * 16)), "l"(SW + (row_34 * 320 + q_2 * 16)));
                        int r_39 = 24 + lane / 4;
                        int _min_35 = ((n_tile_0 * 256 + v * 128 + r_39) < (0) ? (n_tile_0 * 256 + v * 128 + r_39) : (0));
                        int row_35 = ((0) ? _min_35 : n_tile_0 * 256 + v * 128 + r_39);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_39 * 64 + (q_2 ^ r_39 >> 1 & 3) * 16)), "l"(SW + (row_35 * 320 + q_2 * 16)));
                        int r_40 = 32 + lane / 4;
                        int _min_36 = ((n_tile_0 * 256 + v * 128 + r_40) < (0) ? (n_tile_0 * 256 + v * 128 + r_40) : (0));
                        int row_36 = ((0) ? _min_36 : n_tile_0 * 256 + v * 128 + r_40);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_40 * 64 + (q_2 ^ r_40 >> 1 & 3) * 16)), "l"(SW + (row_36 * 320 + q_2 * 16)));
                        int r_41 = 40 + lane / 4;
                        int _min_37 = ((n_tile_0 * 256 + v * 128 + r_41) < (0) ? (n_tile_0 * 256 + v * 128 + r_41) : (0));
                        int row_37 = ((0) ? _min_37 : n_tile_0 * 256 + v * 128 + r_41);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_41 * 64 + (q_2 ^ r_41 >> 1 & 3) * 16)), "l"(SW + (row_37 * 320 + q_2 * 16)));
                        int r_42 = 48 + lane / 4;
                        int _min_38 = ((n_tile_0 * 256 + v * 128 + r_42) < (0) ? (n_tile_0 * 256 + v * 128 + r_42) : (0));
                        int row_38 = ((0) ? _min_38 : n_tile_0 * 256 + v * 128 + r_42);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_42 * 64 + (q_2 ^ r_42 >> 1 & 3) * 16)), "l"(SW + (row_38 * 320 + q_2 * 16)));
                        int r_43 = 56 + lane / 4;
                        int _min_39 = ((n_tile_0 * 256 + v * 128 + r_43) < (0) ? (n_tile_0 * 256 + v * 128 + r_43) : (0));
                        int row_39 = ((0) ? _min_39 : n_tile_0 * 256 + v * 128 + r_43);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_43 * 64 + (q_2 ^ r_43 >> 1 & 3) * 16)), "l"(SW + (row_39 * 320 + q_2 * 16)));
                        int r_44 = 64 + lane / 4;
                        int _min_40 = ((n_tile_0 * 256 + v * 128 + r_44) < (0) ? (n_tile_0 * 256 + v * 128 + r_44) : (0));
                        int row_40 = ((0) ? _min_40 : n_tile_0 * 256 + v * 128 + r_44);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_44 * 64 + (q_2 ^ r_44 >> 1 & 3) * 16)), "l"(SW + (row_40 * 320 + q_2 * 16)));
                        int r_45 = 72 + lane / 4;
                        int _min_41 = ((n_tile_0 * 256 + v * 128 + r_45) < (0) ? (n_tile_0 * 256 + v * 128 + r_45) : (0));
                        int row_41 = ((0) ? _min_41 : n_tile_0 * 256 + v * 128 + r_45);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_45 * 64 + (q_2 ^ r_45 >> 1 & 3) * 16)), "l"(SW + (row_41 * 320 + q_2 * 16)));
                        int r_46 = 80 + lane / 4;
                        int _min_42 = ((n_tile_0 * 256 + v * 128 + r_46) < (0) ? (n_tile_0 * 256 + v * 128 + r_46) : (0));
                        int row_42 = ((0) ? _min_42 : n_tile_0 * 256 + v * 128 + r_46);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_46 * 64 + (q_2 ^ r_46 >> 1 & 3) * 16)), "l"(SW + (row_42 * 320 + q_2 * 16)));
                        int r_47 = 88 + lane / 4;
                        int _min_43 = ((n_tile_0 * 256 + v * 128 + r_47) < (0) ? (n_tile_0 * 256 + v * 128 + r_47) : (0));
                        int row_43 = ((0) ? _min_43 : n_tile_0 * 256 + v * 128 + r_47);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_47 * 64 + (q_2 ^ r_47 >> 1 & 3) * 16)), "l"(SW + (row_43 * 320 + q_2 * 16)));
                        int r_48 = 96 + lane / 4;
                        int _min_44 = ((n_tile_0 * 256 + v * 128 + r_48) < (0) ? (n_tile_0 * 256 + v * 128 + r_48) : (0));
                        int row_44 = ((0) ? _min_44 : n_tile_0 * 256 + v * 128 + r_48);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_48 * 64 + (q_2 ^ r_48 >> 1 & 3) * 16)), "l"(SW + (row_44 * 320 + q_2 * 16)));
                        int r_49 = 104 + lane / 4;
                        int _min_45 = ((n_tile_0 * 256 + v * 128 + r_49) < (0) ? (n_tile_0 * 256 + v * 128 + r_49) : (0));
                        int row_45 = ((0) ? _min_45 : n_tile_0 * 256 + v * 128 + r_49);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_49 * 64 + (q_2 ^ r_49 >> 1 & 3) * 16)), "l"(SW + (row_45 * 320 + q_2 * 16)));
                        int r_50 = 112 + lane / 4;
                        int _min_46 = ((n_tile_0 * 256 + v * 128 + r_50) < (0) ? (n_tile_0 * 256 + v * 128 + r_50) : (0));
                        int row_46 = ((0) ? _min_46 : n_tile_0 * 256 + v * 128 + r_50);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_50 * 64 + (q_2 ^ r_50 >> 1 & 3) * 16)), "l"(SW + (row_46 * 320 + q_2 * 16)));
                        int r_51 = 120 + lane / 4;
                        int _min_47 = ((n_tile_0 * 256 + v * 128 + r_51) < (0) ? (n_tile_0 * 256 + v * 128 + r_51) : (0));
                        int row_47 = ((0) ? _min_47 : n_tile_0 * 256 + v * 128 + r_51);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSW_addr + (unsigned int)(r_51 * 64 + (q_2 ^ r_51 >> 1 & 3) * 16)), "l"(SW + (row_47 * 320 + q_2 * 16)));
                        asm volatile("cp.async.commit_group;");
                    }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(lane * 16)), "r"(sw_regs[0]), "r"(sw_regs[16]), "r"(sw_regs[32]), "r"(sw_regs[48]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[1]), "r"(sw_regs[17]), "r"(sw_regs[33]), "r"(sw_regs[49]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[2]), "r"(sw_regs[18]), "r"(sw_regs[34]), "r"(sw_regs[50]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[3]), "r"(sw_regs[19]), "r"(sw_regs[35]), "r"(sw_regs[51]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sw_stage) * 8), "r"(0) : "memory");
                    }
                    sw_stage += 1;
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_1 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(lane * 16)), "r"(sw_regs[4]), "r"(sw_regs[20]), "r"(sw_regs[36]), "r"(sw_regs[52]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[5]), "r"(sw_regs[21]), "r"(sw_regs[37]), "r"(sw_regs[53]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[6]), "r"(sw_regs[22]), "r"(sw_regs[38]), "r"(sw_regs[54]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[7]), "r"(sw_regs[23]), "r"(sw_regs[39]), "r"(sw_regs[55]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sw_stage) * 8), "r"(0) : "memory");
                    }
                    sw_stage += 1;
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_1 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(lane * 16)), "r"(sw_regs[8]), "r"(sw_regs[24]), "r"(sw_regs[40]), "r"(sw_regs[56]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[9]), "r"(sw_regs[25]), "r"(sw_regs[41]), "r"(sw_regs[57]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[10]), "r"(sw_regs[26]), "r"(sw_regs[42]), "r"(sw_regs[58]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[11]), "r"(sw_regs[27]), "r"(sw_regs[43]), "r"(sw_regs[59]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sw_stage) * 8), "r"(0) : "memory");
                    }
                    sw_stage += 1;
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_1 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(lane * 16)), "r"(sw_regs[12]), "r"(sw_regs[28]), "r"(sw_regs[44]), "r"(sw_regs[60]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[13]), "r"(sw_regs[29]), "r"(sw_regs[45]), "r"(sw_regs[61]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[14]), "r"(sw_regs[30]), "r"(sw_regs[46]), "r"(sw_regs[62]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[15]), "r"(sw_regs[31]), "r"(sw_regs[47]), "r"(sw_regs[63]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sw_stage) * 8), "r"(0) : "memory");
                    }
                    sw_stage += 1;
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_1 ^= 1; }
                }
            }
            asm volatile("cp.async.wait_group 0;");
        }
    }
    // ---- Role: sx_warp ----
    if (warp == 3) {
        { // sx_warp_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int sx_stage = 0;
            alignas(8) unsigned int sx_regs[128];
            if (first < tiles) {
                int group_3 = first / 384;
                int group_m_tiles_3 = ((8) < (m_tiles - group_3 * 8) ? (8) : (m_tiles - group_3 * 8));
                int n_tile_3 = (first - group_3 * 384) / group_m_tiles_3;
                int q_3 = lane % 4;
                int r_52 = lane / 4;
                int _min_0_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_52) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_52) : (M - 1));
                int row_48 = ((1) ? _min_0_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_52);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_52 * 64 + (q_3 ^ r_52 >> 1 & 3) * 16)), "l"(SX + (row_48 * 320 + q_3 * 16)));
                int r_53 = 8 + lane / 4;
                int _min_1_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_53) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_53) : (M - 1));
                int row_49 = ((1) ? _min_1_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_53);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_53 * 64 + (q_3 ^ r_53 >> 1 & 3) * 16)), "l"(SX + (row_49 * 320 + q_3 * 16)));
                int r_54 = 16 + lane / 4;
                int _min_2_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_54) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_54) : (M - 1));
                int row_50 = ((1) ? _min_2_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_54);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_54 * 64 + (q_3 ^ r_54 >> 1 & 3) * 16)), "l"(SX + (row_50 * 320 + q_3 * 16)));
                int r_55 = 24 + lane / 4;
                int _min_3_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_55) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_55) : (M - 1));
                int row_51 = ((1) ? _min_3_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_55);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_55 * 64 + (q_3 ^ r_55 >> 1 & 3) * 16)), "l"(SX + (row_51 * 320 + q_3 * 16)));
                int r_56 = 32 + lane / 4;
                int _min_4_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_56) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_56) : (M - 1));
                int row_52 = ((1) ? _min_4_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_56);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_56 * 64 + (q_3 ^ r_56 >> 1 & 3) * 16)), "l"(SX + (row_52 * 320 + q_3 * 16)));
                int r_57 = 40 + lane / 4;
                int _min_5_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_57) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_57) : (M - 1));
                int row_53 = ((1) ? _min_5_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_57);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_57 * 64 + (q_3 ^ r_57 >> 1 & 3) * 16)), "l"(SX + (row_53 * 320 + q_3 * 16)));
                int r_58 = 48 + lane / 4;
                int _min_6_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_58) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_58) : (M - 1));
                int row_54 = ((1) ? _min_6_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_58);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_58 * 64 + (q_3 ^ r_58 >> 1 & 3) * 16)), "l"(SX + (row_54 * 320 + q_3 * 16)));
                int r_59 = 56 + lane / 4;
                int _min_7_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_59) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_59) : (M - 1));
                int row_55 = ((1) ? _min_7_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_59);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_59 * 64 + (q_3 ^ r_59 >> 1 & 3) * 16)), "l"(SX + (row_55 * 320 + q_3 * 16)));
                int r_60 = 64 + lane / 4;
                int _min_8_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_60) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_60) : (M - 1));
                int row_56 = ((1) ? _min_8_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_60);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_60 * 64 + (q_3 ^ r_60 >> 1 & 3) * 16)), "l"(SX + (row_56 * 320 + q_3 * 16)));
                int r_61 = 72 + lane / 4;
                int _min_9_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_61) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_61) : (M - 1));
                int row_57 = ((1) ? _min_9_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_61);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_61 * 64 + (q_3 ^ r_61 >> 1 & 3) * 16)), "l"(SX + (row_57 * 320 + q_3 * 16)));
                int r_62 = 80 + lane / 4;
                int _min_10_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_62) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_62) : (M - 1));
                int row_58 = ((1) ? _min_10_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_62);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_62 * 64 + (q_3 ^ r_62 >> 1 & 3) * 16)), "l"(SX + (row_58 * 320 + q_3 * 16)));
                int r_63 = 88 + lane / 4;
                int _min_11_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_63) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_63) : (M - 1));
                int row_59 = ((1) ? _min_11_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_63);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_63 * 64 + (q_3 ^ r_63 >> 1 & 3) * 16)), "l"(SX + (row_59 * 320 + q_3 * 16)));
                int r_64 = 96 + lane / 4;
                int _min_12_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_64) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_64) : (M - 1));
                int row_60 = ((1) ? _min_12_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_64);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_64 * 64 + (q_3 ^ r_64 >> 1 & 3) * 16)), "l"(SX + (row_60 * 320 + q_3 * 16)));
                int r_65 = 104 + lane / 4;
                int _min_13_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_65) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_65) : (M - 1));
                int row_61 = ((1) ? _min_13_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_65);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_65 * 64 + (q_3 ^ r_65 >> 1 & 3) * 16)), "l"(SX + (row_61 * 320 + q_3 * 16)));
                int r_66 = 112 + lane / 4;
                int _min_14_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_66) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_66) : (M - 1));
                int row_62 = ((1) ? _min_14_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_66);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_66 * 64 + (q_3 ^ r_66 >> 1 & 3) * 16)), "l"(SX + (row_62 * 320 + q_3 * 16)));
                int r_67 = 120 + lane / 4;
                int _min_15_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_67) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_67) : (M - 1));
                int row_63 = ((1) ? _min_15_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_67);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_67 * 64 + (q_3 ^ r_67 >> 1 & 3) * 16)), "l"(SX + (row_63 * 320 + q_3 * 16)));
                int r_68 = 128 + lane / 4;
                int _min_16_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_68) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_68) : (M - 1));
                int row_64 = ((1) ? _min_16_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_68);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_68 * 64 + (q_3 ^ r_68 >> 1 & 3) * 16)), "l"(SX + (row_64 * 320 + q_3 * 16)));
                int r_69 = 136 + lane / 4;
                int _min_17_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_69) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_69) : (M - 1));
                int row_65 = ((1) ? _min_17_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_69);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_69 * 64 + (q_3 ^ r_69 >> 1 & 3) * 16)), "l"(SX + (row_65 * 320 + q_3 * 16)));
                int r_70 = 144 + lane / 4;
                int _min_18_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_70) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_70) : (M - 1));
                int row_66 = ((1) ? _min_18_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_70);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_70 * 64 + (q_3 ^ r_70 >> 1 & 3) * 16)), "l"(SX + (row_66 * 320 + q_3 * 16)));
                int r_71 = 152 + lane / 4;
                int _min_19_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_71) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_71) : (M - 1));
                int row_67 = ((1) ? _min_19_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_71);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_71 * 64 + (q_3 ^ r_71 >> 1 & 3) * 16)), "l"(SX + (row_67 * 320 + q_3 * 16)));
                int r_72 = 160 + lane / 4;
                int _min_20_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_72) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_72) : (M - 1));
                int row_68 = ((1) ? _min_20_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_72);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_72 * 64 + (q_3 ^ r_72 >> 1 & 3) * 16)), "l"(SX + (row_68 * 320 + q_3 * 16)));
                int r_73 = 168 + lane / 4;
                int _min_21_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_73) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_73) : (M - 1));
                int row_69 = ((1) ? _min_21_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_73);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_73 * 64 + (q_3 ^ r_73 >> 1 & 3) * 16)), "l"(SX + (row_69 * 320 + q_3 * 16)));
                int r_74 = 176 + lane / 4;
                int _min_22_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_74) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_74) : (M - 1));
                int row_70 = ((1) ? _min_22_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_74);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_74 * 64 + (q_3 ^ r_74 >> 1 & 3) * 16)), "l"(SX + (row_70 * 320 + q_3 * 16)));
                int r_75 = 184 + lane / 4;
                int _min_23_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_75) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_75) : (M - 1));
                int row_71 = ((1) ? _min_23_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_75);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_75 * 64 + (q_3 ^ r_75 >> 1 & 3) * 16)), "l"(SX + (row_71 * 320 + q_3 * 16)));
                int r_76 = 192 + lane / 4;
                int _min_24_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_76) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_76) : (M - 1));
                int row_72 = ((1) ? _min_24_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_76);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_76 * 64 + (q_3 ^ r_76 >> 1 & 3) * 16)), "l"(SX + (row_72 * 320 + q_3 * 16)));
                int r_77 = 200 + lane / 4;
                int _min_25_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_77) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_77) : (M - 1));
                int row_73 = ((1) ? _min_25_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_77);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_77 * 64 + (q_3 ^ r_77 >> 1 & 3) * 16)), "l"(SX + (row_73 * 320 + q_3 * 16)));
                int r_78 = 208 + lane / 4;
                int _min_26_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_78) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_78) : (M - 1));
                int row_74 = ((1) ? _min_26_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_78);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_78 * 64 + (q_3 ^ r_78 >> 1 & 3) * 16)), "l"(SX + (row_74 * 320 + q_3 * 16)));
                int r_79 = 216 + lane / 4;
                int _min_27_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_79) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_79) : (M - 1));
                int row_75 = ((1) ? _min_27_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_79);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_79 * 64 + (q_3 ^ r_79 >> 1 & 3) * 16)), "l"(SX + (row_75 * 320 + q_3 * 16)));
                int r_80 = 224 + lane / 4;
                int _min_28_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_80) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_80) : (M - 1));
                int row_76 = ((1) ? _min_28_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_80);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_80 * 64 + (q_3 ^ r_80 >> 1 & 3) * 16)), "l"(SX + (row_76 * 320 + q_3 * 16)));
                int r_81 = 232 + lane / 4;
                int _min_29_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_81) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_81) : (M - 1));
                int row_77 = ((1) ? _min_29_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_81);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_81 * 64 + (q_3 ^ r_81 >> 1 & 3) * 16)), "l"(SX + (row_77 * 320 + q_3 * 16)));
                int r_82 = 240 + lane / 4;
                int _min_30_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_82) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_82) : (M - 1));
                int row_78 = ((1) ? _min_30_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_82);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_82 * 64 + (q_3 ^ r_82 >> 1 & 3) * 16)), "l"(SX + (row_78 * 320 + q_3 * 16)));
                int r_83 = 248 + lane / 4;
                int _min_31_1 = (((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_83) < (M - 1) ? ((first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_83) : (M - 1));
                int row_79 = ((1) ? _min_31_1 : (first - group_3 * 384 - n_tile_3 * group_m_tiles_3 + group_3 * 8) * 256 + r_83);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(RSX_addr + (unsigned int)(r_83 * 64 + (q_3 ^ r_83 >> 1 & 3) * 16)), "l"(SX + (row_79 * 320 + q_3 * 16)));
                asm volatile("cp.async.commit_group;");
            }
            unsigned int _phase_empty_2 = 1;
            #pragma unroll 1
            for (int tile_3 = first; tile_3 < tiles; tile_3 += step) {
                int group_4 = tile_3 / 384;
                int group_m_tiles_4 = ((8) < (m_tiles - group_4 * 8) ? (8) : (m_tiles - group_4 * 8));
                int n_tile_4 = (tile_3 - group_4 * 384) / group_m_tiles_4;
                #pragma unroll 1
                for (int kt0_1 = 0; kt0_1 < 20; kt0_1 += 4) {
                    asm volatile("cp.async.wait_group 0;");
                    __syncwarp();
                    int r_84 = lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(0) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(4) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(8) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(12) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 3) * 16)));
                    int r_85 = 32 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(16) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(20) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(24) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(28) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 3) * 16)));
                    int r_86 = 64 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[32])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(32) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[36])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(36) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[40])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(40) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[44])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(44) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 3) * 16)));
                    int r_87 = 96 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[48])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(48) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[52])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(52) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[56])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(56) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[60])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(60) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 3) * 16)));
                    int r_88 = 128 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[64])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(64) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(64) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(64) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[68])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(68) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(68) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(68) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[72])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(72) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(72) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(72) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[76])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(76) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(76) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(76) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 3) * 16)));
                    int r_89 = 160 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[80])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(80) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(80) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(80) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[84])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(84) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(84) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(84) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[88])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(88) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(88) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(88) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[92])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(92) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(92) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(92) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 3) * 16)));
                    int r_90 = 192 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[96])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(96) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(96) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(96) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[100])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(100) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(100) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(100) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[104])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(104) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(104) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(104) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[108])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(108) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(108) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(108) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 3) * 16)));
                    int r_91 = 224 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[112])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(112) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(112) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(112) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[116])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(116) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(116) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(116) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[120])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(120) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(120) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(120) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[124])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(124) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(124) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(124) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 3) * 16)));
                    __syncwarp();
                    if (kt0_1 + 4 < 20) {
                        int q_4 = lane % 4;
                        int r_92 = lane / 4;
                        int _min_32_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_92) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_92) : (M - 1));
                        int row_80 = ((1) ? _min_32_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_92);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_92 * 64 + (q_4 ^ r_92 >> 1 & 3) * 16)), "l"(SX + (row_80 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_93 = 8 + lane / 4;
                        int _min_33_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_93) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_93) : (M - 1));
                        int row_81 = ((1) ? _min_33_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_93);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_93 * 64 + (q_4 ^ r_93 >> 1 & 3) * 16)), "l"(SX + (row_81 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_94 = 16 + lane / 4;
                        int _min_34_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_94) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_94) : (M - 1));
                        int row_82 = ((1) ? _min_34_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_94);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_94 * 64 + (q_4 ^ r_94 >> 1 & 3) * 16)), "l"(SX + (row_82 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_95 = 24 + lane / 4;
                        int _min_35_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_95) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_95) : (M - 1));
                        int row_83 = ((1) ? _min_35_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_95);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_95 * 64 + (q_4 ^ r_95 >> 1 & 3) * 16)), "l"(SX + (row_83 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_96 = 32 + lane / 4;
                        int _min_36_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_96) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_96) : (M - 1));
                        int row_84 = ((1) ? _min_36_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_96);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_96 * 64 + (q_4 ^ r_96 >> 1 & 3) * 16)), "l"(SX + (row_84 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_97 = 40 + lane / 4;
                        int _min_37_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_97) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_97) : (M - 1));
                        int row_85 = ((1) ? _min_37_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_97);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_97 * 64 + (q_4 ^ r_97 >> 1 & 3) * 16)), "l"(SX + (row_85 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_98 = 48 + lane / 4;
                        int _min_38_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_98) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_98) : (M - 1));
                        int row_86 = ((1) ? _min_38_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_98);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_98 * 64 + (q_4 ^ r_98 >> 1 & 3) * 16)), "l"(SX + (row_86 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_99 = 56 + lane / 4;
                        int _min_39_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_99) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_99) : (M - 1));
                        int row_87 = ((1) ? _min_39_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_99);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_99 * 64 + (q_4 ^ r_99 >> 1 & 3) * 16)), "l"(SX + (row_87 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_100 = 64 + lane / 4;
                        int _min_40_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_100) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_100) : (M - 1));
                        int row_88 = ((1) ? _min_40_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_100);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_100 * 64 + (q_4 ^ r_100 >> 1 & 3) * 16)), "l"(SX + (row_88 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_101 = 72 + lane / 4;
                        int _min_41_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_101) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_101) : (M - 1));
                        int row_89 = ((1) ? _min_41_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_101);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_101 * 64 + (q_4 ^ r_101 >> 1 & 3) * 16)), "l"(SX + (row_89 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_102 = 80 + lane / 4;
                        int _min_42_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_102) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_102) : (M - 1));
                        int row_90 = ((1) ? _min_42_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_102);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_102 * 64 + (q_4 ^ r_102 >> 1 & 3) * 16)), "l"(SX + (row_90 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_103 = 88 + lane / 4;
                        int _min_43_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_103) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_103) : (M - 1));
                        int row_91 = ((1) ? _min_43_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_103);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_103 * 64 + (q_4 ^ r_103 >> 1 & 3) * 16)), "l"(SX + (row_91 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_104 = 96 + lane / 4;
                        int _min_44_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_104) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_104) : (M - 1));
                        int row_92 = ((1) ? _min_44_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_104);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_104 * 64 + (q_4 ^ r_104 >> 1 & 3) * 16)), "l"(SX + (row_92 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_105 = 104 + lane / 4;
                        int _min_45_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_105) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_105) : (M - 1));
                        int row_93 = ((1) ? _min_45_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_105);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_105 * 64 + (q_4 ^ r_105 >> 1 & 3) * 16)), "l"(SX + (row_93 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_106 = 112 + lane / 4;
                        int _min_46_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_106) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_106) : (M - 1));
                        int row_94 = ((1) ? _min_46_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_106);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_106 * 64 + (q_4 ^ r_106 >> 1 & 3) * 16)), "l"(SX + (row_94 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_107 = 120 + lane / 4;
                        int _min_47_1 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_107) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_107) : (M - 1));
                        int row_95 = ((1) ? _min_47_1 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_107);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_107 * 64 + (q_4 ^ r_107 >> 1 & 3) * 16)), "l"(SX + (row_95 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_108 = 128 + lane / 4;
                        int _min_48 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_108) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_108) : (M - 1));
                        int row_96 = ((1) ? _min_48 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_108);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_108 * 64 + (q_4 ^ r_108 >> 1 & 3) * 16)), "l"(SX + (row_96 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_109 = 136 + lane / 4;
                        int _min_49 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_109) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_109) : (M - 1));
                        int row_97 = ((1) ? _min_49 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_109);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_109 * 64 + (q_4 ^ r_109 >> 1 & 3) * 16)), "l"(SX + (row_97 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_110 = 144 + lane / 4;
                        int _min_50 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_110) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_110) : (M - 1));
                        int row_98 = ((1) ? _min_50 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_110);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_110 * 64 + (q_4 ^ r_110 >> 1 & 3) * 16)), "l"(SX + (row_98 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_111 = 152 + lane / 4;
                        int _min_51 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_111) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_111) : (M - 1));
                        int row_99 = ((1) ? _min_51 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_111);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_111 * 64 + (q_4 ^ r_111 >> 1 & 3) * 16)), "l"(SX + (row_99 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_112 = 160 + lane / 4;
                        int _min_52 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_112) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_112) : (M - 1));
                        int row_100 = ((1) ? _min_52 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_112);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_112 * 64 + (q_4 ^ r_112 >> 1 & 3) * 16)), "l"(SX + (row_100 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_113 = 168 + lane / 4;
                        int _min_53 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_113) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_113) : (M - 1));
                        int row_101 = ((1) ? _min_53 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_113);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_113 * 64 + (q_4 ^ r_113 >> 1 & 3) * 16)), "l"(SX + (row_101 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_114 = 176 + lane / 4;
                        int _min_54 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_114) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_114) : (M - 1));
                        int row_102 = ((1) ? _min_54 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_114);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_114 * 64 + (q_4 ^ r_114 >> 1 & 3) * 16)), "l"(SX + (row_102 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_115 = 184 + lane / 4;
                        int _min_55 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_115) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_115) : (M - 1));
                        int row_103 = ((1) ? _min_55 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_115);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_115 * 64 + (q_4 ^ r_115 >> 1 & 3) * 16)), "l"(SX + (row_103 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_116 = 192 + lane / 4;
                        int _min_56 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_116) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_116) : (M - 1));
                        int row_104 = ((1) ? _min_56 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_116);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_116 * 64 + (q_4 ^ r_116 >> 1 & 3) * 16)), "l"(SX + (row_104 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_117 = 200 + lane / 4;
                        int _min_57 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_117) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_117) : (M - 1));
                        int row_105 = ((1) ? _min_57 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_117);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_117 * 64 + (q_4 ^ r_117 >> 1 & 3) * 16)), "l"(SX + (row_105 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_118 = 208 + lane / 4;
                        int _min_58 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_118) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_118) : (M - 1));
                        int row_106 = ((1) ? _min_58 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_118);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_118 * 64 + (q_4 ^ r_118 >> 1 & 3) * 16)), "l"(SX + (row_106 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_119 = 216 + lane / 4;
                        int _min_59 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_119) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_119) : (M - 1));
                        int row_107 = ((1) ? _min_59 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_119);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_119 * 64 + (q_4 ^ r_119 >> 1 & 3) * 16)), "l"(SX + (row_107 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_120 = 224 + lane / 4;
                        int _min_60 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_120) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_120) : (M - 1));
                        int row_108 = ((1) ? _min_60 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_120);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_120 * 64 + (q_4 ^ r_120 >> 1 & 3) * 16)), "l"(SX + (row_108 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_121 = 232 + lane / 4;
                        int _min_61 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_121) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_121) : (M - 1));
                        int row_109 = ((1) ? _min_61 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_121);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_121 * 64 + (q_4 ^ r_121 >> 1 & 3) * 16)), "l"(SX + (row_109 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_122 = 240 + lane / 4;
                        int _min_62 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_122) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_122) : (M - 1));
                        int row_110 = ((1) ? _min_62 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_122);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_122 * 64 + (q_4 ^ r_122 >> 1 & 3) * 16)), "l"(SX + (row_110 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_123 = 248 + lane / 4;
                        int _min_63 = (((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_123) < (M - 1) ? ((tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_123) : (M - 1));
                        int row_111 = ((1) ? _min_63 : (tile_3 - group_4 * 384 - n_tile_4 * group_m_tiles_4 + group_4 * 8) * 256 + r_123);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_123 * 64 + (q_4 ^ r_123 >> 1 & 3) * 16)), "l"(SX + (row_111 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        asm volatile("cp.async.commit_group;");
                    } else if (tile_3 + step < tiles) {
                        int group_1_1 = (tile_3 + step) / 384;
                        int group_m_tiles_1_1 = ((8) < (m_tiles - group_1_1 * 8) ? (8) : (m_tiles - group_1_1 * 8));
                        int n_tile_1_1 = (tile_3 + step - group_1_1 * 384) / group_m_tiles_1_1;
                        int q_5 = lane % 4;
                        int r_124 = lane / 4;
                        int _min_64 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_124) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_124) : (M - 1));
                        int row_112 = ((1) ? _min_64 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_124);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_124 * 64 + (q_5 ^ r_124 >> 1 & 3) * 16)), "l"(SX + (row_112 * 320 + q_5 * 16)));
                        int r_125 = 8 + lane / 4;
                        int _min_65 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_125) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_125) : (M - 1));
                        int row_113 = ((1) ? _min_65 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_125);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_125 * 64 + (q_5 ^ r_125 >> 1 & 3) * 16)), "l"(SX + (row_113 * 320 + q_5 * 16)));
                        int r_126 = 16 + lane / 4;
                        int _min_66 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_126) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_126) : (M - 1));
                        int row_114 = ((1) ? _min_66 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_126);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_126 * 64 + (q_5 ^ r_126 >> 1 & 3) * 16)), "l"(SX + (row_114 * 320 + q_5 * 16)));
                        int r_127 = 24 + lane / 4;
                        int _min_67 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_127) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_127) : (M - 1));
                        int row_115 = ((1) ? _min_67 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_127);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_127 * 64 + (q_5 ^ r_127 >> 1 & 3) * 16)), "l"(SX + (row_115 * 320 + q_5 * 16)));
                        int r_128 = 32 + lane / 4;
                        int _min_68 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_128) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_128) : (M - 1));
                        int row_116 = ((1) ? _min_68 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_128);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_128 * 64 + (q_5 ^ r_128 >> 1 & 3) * 16)), "l"(SX + (row_116 * 320 + q_5 * 16)));
                        int r_129 = 40 + lane / 4;
                        int _min_69 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_129) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_129) : (M - 1));
                        int row_117 = ((1) ? _min_69 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_129);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_129 * 64 + (q_5 ^ r_129 >> 1 & 3) * 16)), "l"(SX + (row_117 * 320 + q_5 * 16)));
                        int r_130 = 48 + lane / 4;
                        int _min_70 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_130) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_130) : (M - 1));
                        int row_118 = ((1) ? _min_70 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_130);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_130 * 64 + (q_5 ^ r_130 >> 1 & 3) * 16)), "l"(SX + (row_118 * 320 + q_5 * 16)));
                        int r_131 = 56 + lane / 4;
                        int _min_71 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_131) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_131) : (M - 1));
                        int row_119 = ((1) ? _min_71 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_131);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_131 * 64 + (q_5 ^ r_131 >> 1 & 3) * 16)), "l"(SX + (row_119 * 320 + q_5 * 16)));
                        int r_132 = 64 + lane / 4;
                        int _min_72 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_132) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_132) : (M - 1));
                        int row_120 = ((1) ? _min_72 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_132);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_132 * 64 + (q_5 ^ r_132 >> 1 & 3) * 16)), "l"(SX + (row_120 * 320 + q_5 * 16)));
                        int r_133 = 72 + lane / 4;
                        int _min_73 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_133) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_133) : (M - 1));
                        int row_121 = ((1) ? _min_73 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_133);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_133 * 64 + (q_5 ^ r_133 >> 1 & 3) * 16)), "l"(SX + (row_121 * 320 + q_5 * 16)));
                        int r_134 = 80 + lane / 4;
                        int _min_74 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_134) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_134) : (M - 1));
                        int row_122 = ((1) ? _min_74 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_134);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_134 * 64 + (q_5 ^ r_134 >> 1 & 3) * 16)), "l"(SX + (row_122 * 320 + q_5 * 16)));
                        int r_135 = 88 + lane / 4;
                        int _min_75 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_135) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_135) : (M - 1));
                        int row_123 = ((1) ? _min_75 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_135);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_135 * 64 + (q_5 ^ r_135 >> 1 & 3) * 16)), "l"(SX + (row_123 * 320 + q_5 * 16)));
                        int r_136 = 96 + lane / 4;
                        int _min_76 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_136) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_136) : (M - 1));
                        int row_124 = ((1) ? _min_76 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_136);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_136 * 64 + (q_5 ^ r_136 >> 1 & 3) * 16)), "l"(SX + (row_124 * 320 + q_5 * 16)));
                        int r_137 = 104 + lane / 4;
                        int _min_77 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_137) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_137) : (M - 1));
                        int row_125 = ((1) ? _min_77 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_137);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_137 * 64 + (q_5 ^ r_137 >> 1 & 3) * 16)), "l"(SX + (row_125 * 320 + q_5 * 16)));
                        int r_138 = 112 + lane / 4;
                        int _min_78 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_138) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_138) : (M - 1));
                        int row_126 = ((1) ? _min_78 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_138);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_138 * 64 + (q_5 ^ r_138 >> 1 & 3) * 16)), "l"(SX + (row_126 * 320 + q_5 * 16)));
                        int r_139 = 120 + lane / 4;
                        int _min_79 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_139) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_139) : (M - 1));
                        int row_127 = ((1) ? _min_79 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_139);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_139 * 64 + (q_5 ^ r_139 >> 1 & 3) * 16)), "l"(SX + (row_127 * 320 + q_5 * 16)));
                        int r_140 = 128 + lane / 4;
                        int _min_80 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_140) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_140) : (M - 1));
                        int row_128 = ((1) ? _min_80 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_140);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_140 * 64 + (q_5 ^ r_140 >> 1 & 3) * 16)), "l"(SX + (row_128 * 320 + q_5 * 16)));
                        int r_141 = 136 + lane / 4;
                        int _min_81 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_141) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_141) : (M - 1));
                        int row_129 = ((1) ? _min_81 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_141);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_141 * 64 + (q_5 ^ r_141 >> 1 & 3) * 16)), "l"(SX + (row_129 * 320 + q_5 * 16)));
                        int r_142 = 144 + lane / 4;
                        int _min_82 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_142) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_142) : (M - 1));
                        int row_130 = ((1) ? _min_82 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_142);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_142 * 64 + (q_5 ^ r_142 >> 1 & 3) * 16)), "l"(SX + (row_130 * 320 + q_5 * 16)));
                        int r_143 = 152 + lane / 4;
                        int _min_83 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_143) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_143) : (M - 1));
                        int row_131 = ((1) ? _min_83 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_143);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_143 * 64 + (q_5 ^ r_143 >> 1 & 3) * 16)), "l"(SX + (row_131 * 320 + q_5 * 16)));
                        int r_144 = 160 + lane / 4;
                        int _min_84 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_144) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_144) : (M - 1));
                        int row_132 = ((1) ? _min_84 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_144);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_144 * 64 + (q_5 ^ r_144 >> 1 & 3) * 16)), "l"(SX + (row_132 * 320 + q_5 * 16)));
                        int r_145 = 168 + lane / 4;
                        int _min_85 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_145) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_145) : (M - 1));
                        int row_133 = ((1) ? _min_85 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_145);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_145 * 64 + (q_5 ^ r_145 >> 1 & 3) * 16)), "l"(SX + (row_133 * 320 + q_5 * 16)));
                        int r_146 = 176 + lane / 4;
                        int _min_86 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_146) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_146) : (M - 1));
                        int row_134 = ((1) ? _min_86 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_146);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_146 * 64 + (q_5 ^ r_146 >> 1 & 3) * 16)), "l"(SX + (row_134 * 320 + q_5 * 16)));
                        int r_147 = 184 + lane / 4;
                        int _min_87 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_147) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_147) : (M - 1));
                        int row_135 = ((1) ? _min_87 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_147);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_147 * 64 + (q_5 ^ r_147 >> 1 & 3) * 16)), "l"(SX + (row_135 * 320 + q_5 * 16)));
                        int r_148 = 192 + lane / 4;
                        int _min_88 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_148) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_148) : (M - 1));
                        int row_136 = ((1) ? _min_88 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_148);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_148 * 64 + (q_5 ^ r_148 >> 1 & 3) * 16)), "l"(SX + (row_136 * 320 + q_5 * 16)));
                        int r_149 = 200 + lane / 4;
                        int _min_89 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_149) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_149) : (M - 1));
                        int row_137 = ((1) ? _min_89 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_149);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_149 * 64 + (q_5 ^ r_149 >> 1 & 3) * 16)), "l"(SX + (row_137 * 320 + q_5 * 16)));
                        int r_150 = 208 + lane / 4;
                        int _min_90 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_150) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_150) : (M - 1));
                        int row_138 = ((1) ? _min_90 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_150);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_150 * 64 + (q_5 ^ r_150 >> 1 & 3) * 16)), "l"(SX + (row_138 * 320 + q_5 * 16)));
                        int r_151 = 216 + lane / 4;
                        int _min_91 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_151) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_151) : (M - 1));
                        int row_139 = ((1) ? _min_91 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_151);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_151 * 64 + (q_5 ^ r_151 >> 1 & 3) * 16)), "l"(SX + (row_139 * 320 + q_5 * 16)));
                        int r_152 = 224 + lane / 4;
                        int _min_92 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_152) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_152) : (M - 1));
                        int row_140 = ((1) ? _min_92 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_152);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_152 * 64 + (q_5 ^ r_152 >> 1 & 3) * 16)), "l"(SX + (row_140 * 320 + q_5 * 16)));
                        int r_153 = 232 + lane / 4;
                        int _min_93 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_153) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_153) : (M - 1));
                        int row_141 = ((1) ? _min_93 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_153);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_153 * 64 + (q_5 ^ r_153 >> 1 & 3) * 16)), "l"(SX + (row_141 * 320 + q_5 * 16)));
                        int r_154 = 240 + lane / 4;
                        int _min_94 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_154) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_154) : (M - 1));
                        int row_142 = ((1) ? _min_94 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_154);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_154 * 64 + (q_5 ^ r_154 >> 1 & 3) * 16)), "l"(SX + (row_142 * 320 + q_5 * 16)));
                        int r_155 = 248 + lane / 4;
                        int _min_95 = (((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_155) < (M - 1) ? ((tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_155) : (M - 1));
                        int row_143 = ((1) ? _min_95 : (tile_3 + step - group_1_1 * 384 - n_tile_1_1 * group_m_tiles_1_1 + group_1_1 * 8) * 256 + r_155);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(RSX_addr + (unsigned int)(r_155 * 64 + (q_5 ^ r_155 >> 1 & 3) * 16)), "l"(SX + (row_143 * 320 + q_5 * 16)));
                        asm volatile("cp.async.commit_group;");
                    }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(lane * 16)), "r"(sx_regs[0]), "r"(sx_regs[16]), "r"(sx_regs[32]), "r"(sx_regs[48]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[64]), "r"(sx_regs[80]), "r"(sx_regs[96]), "r"(sx_regs[112]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[1]), "r"(sx_regs[17]), "r"(sx_regs[33]), "r"(sx_regs[49]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[65]), "r"(sx_regs[81]), "r"(sx_regs[97]), "r"(sx_regs[113]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sx_regs[2]), "r"(sx_regs[18]), "r"(sx_regs[34]), "r"(sx_regs[50]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sx_regs[66]), "r"(sx_regs[82]), "r"(sx_regs[98]), "r"(sx_regs[114]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sx_regs[3]), "r"(sx_regs[19]), "r"(sx_regs[35]), "r"(sx_regs[51]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sx_regs[67]), "r"(sx_regs[83]), "r"(sx_regs[99]), "r"(sx_regs[115]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sx_stage) * 8), "r"(0) : "memory");
                    }
                    sx_stage += 1;
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_2 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(lane * 16)), "r"(sx_regs[4]), "r"(sx_regs[20]), "r"(sx_regs[36]), "r"(sx_regs[52]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[68]), "r"(sx_regs[84]), "r"(sx_regs[100]), "r"(sx_regs[116]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[5]), "r"(sx_regs[21]), "r"(sx_regs[37]), "r"(sx_regs[53]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[69]), "r"(sx_regs[85]), "r"(sx_regs[101]), "r"(sx_regs[117]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sx_regs[6]), "r"(sx_regs[22]), "r"(sx_regs[38]), "r"(sx_regs[54]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sx_regs[70]), "r"(sx_regs[86]), "r"(sx_regs[102]), "r"(sx_regs[118]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sx_regs[7]), "r"(sx_regs[23]), "r"(sx_regs[39]), "r"(sx_regs[55]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sx_regs[71]), "r"(sx_regs[87]), "r"(sx_regs[103]), "r"(sx_regs[119]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sx_stage) * 8), "r"(0) : "memory");
                    }
                    sx_stage += 1;
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_2 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(lane * 16)), "r"(sx_regs[8]), "r"(sx_regs[24]), "r"(sx_regs[40]), "r"(sx_regs[56]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[72]), "r"(sx_regs[88]), "r"(sx_regs[104]), "r"(sx_regs[120]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[9]), "r"(sx_regs[25]), "r"(sx_regs[41]), "r"(sx_regs[57]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[73]), "r"(sx_regs[89]), "r"(sx_regs[105]), "r"(sx_regs[121]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sx_regs[10]), "r"(sx_regs[26]), "r"(sx_regs[42]), "r"(sx_regs[58]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sx_regs[74]), "r"(sx_regs[90]), "r"(sx_regs[106]), "r"(sx_regs[122]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sx_regs[11]), "r"(sx_regs[27]), "r"(sx_regs[43]), "r"(sx_regs[59]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sx_regs[75]), "r"(sx_regs[91]), "r"(sx_regs[107]), "r"(sx_regs[123]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sx_stage) * 8), "r"(0) : "memory");
                    }
                    sx_stage += 1;
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_2 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(lane * 16)), "r"(sx_regs[12]), "r"(sx_regs[28]), "r"(sx_regs[44]), "r"(sx_regs[60]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[76]), "r"(sx_regs[92]), "r"(sx_regs[108]), "r"(sx_regs[124]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[13]), "r"(sx_regs[29]), "r"(sx_regs[45]), "r"(sx_regs[61]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[77]), "r"(sx_regs[93]), "r"(sx_regs[109]), "r"(sx_regs[125]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sx_regs[14]), "r"(sx_regs[30]), "r"(sx_regs[46]), "r"(sx_regs[62]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sx_regs[78]), "r"(sx_regs[94]), "r"(sx_regs[110]), "r"(sx_regs[126]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sx_regs[15]), "r"(sx_regs[31]), "r"(sx_regs[47]), "r"(sx_regs[63]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sx_regs[79]), "r"(sx_regs[95]), "r"(sx_regs[111]), "r"(sx_regs[127]) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(full_addr + (sx_stage) * 8), "r"(0) : "memory");
                    }
                    sx_stage += 1;
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_2 ^= 1; }
                }
            }
            asm volatile("cp.async.wait_group 0;");
        }
    }
    // ---- Role: epilogue ----
    if (warp >= 4 && warp <= 7) {
        { // epilogue_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            const int epi_warp = warp - 4;
            float scale = g_x[0] * g_w[0];
            int odd = lane % 2;
            alignas(8) float accum[32];
            alignas(8) float xch[16];
            alignas(8) unsigned int words[128];
            unsigned int _phase_acc_full = 0;
            #pragma unroll 1
            for (int tile_4 = first; tile_4 < tiles; tile_4 += step) {
                int group_5 = tile_4 / 384;
                int group_m_tiles_5 = ((8) < (m_tiles - group_5 * 8) ? (8) : (m_tiles - group_5 * 8));
                int n_tile_5 = (tile_4 - group_5 * 384) / group_m_tiles_5;
                int m_tile_1 = tile_4 - group_5 * 384 - n_tile_5 * group_m_tiles_5 + group_5 * 8;
                int n_pair = n_tile_5 * 256 + v * 128 + epi_warp * 32 + lane - odd;
                int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16);
                mbarrier_wait_cluster_hint(acc_full_addr, _phase_acc_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_0 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_0;
                uint32_t _cvt_rn_f16x2_f32_1;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_1) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[0] = _cvt_rn_f16x2_f32_1;
                float _shfl_xor_sync_2 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_2;
                uint32_t _cvt_rn_f16x2_f32_3;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_3) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[1] = _cvt_rn_f16x2_f32_3;
                float _shfl_xor_sync_4 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_4;
                uint32_t _cvt_rn_f16x2_f32_5;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_5) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[2] = _cvt_rn_f16x2_f32_5;
                float _shfl_xor_sync_6 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_6;
                uint32_t _cvt_rn_f16x2_f32_7;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_7) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[3] = _cvt_rn_f16x2_f32_7;
                float _shfl_xor_sync_8 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_8;
                uint32_t _cvt_rn_f16x2_f32_9;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_9) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[4] = _cvt_rn_f16x2_f32_9;
                float _shfl_xor_sync_10 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_10;
                uint32_t _cvt_rn_f16x2_f32_11;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_11) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[5] = _cvt_rn_f16x2_f32_11;
                float _shfl_xor_sync_12 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_12;
                uint32_t _cvt_rn_f16x2_f32_13;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_13) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[6] = _cvt_rn_f16x2_f32_13;
                float _shfl_xor_sync_14 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_14;
                uint32_t _cvt_rn_f16x2_f32_15;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_15) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[7] = _cvt_rn_f16x2_f32_15;
                float _shfl_xor_sync_16 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_16;
                uint32_t _cvt_rn_f16x2_f32_17;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_17) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[8] = _cvt_rn_f16x2_f32_17;
                float _shfl_xor_sync_18 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_18;
                uint32_t _cvt_rn_f16x2_f32_19;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_19) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[9] = _cvt_rn_f16x2_f32_19;
                float _shfl_xor_sync_20 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_20;
                uint32_t _cvt_rn_f16x2_f32_21;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_21) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[10] = _cvt_rn_f16x2_f32_21;
                float _shfl_xor_sync_22 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_22;
                uint32_t _cvt_rn_f16x2_f32_23;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_23) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[11] = _cvt_rn_f16x2_f32_23;
                float _shfl_xor_sync_24 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_24;
                uint32_t _cvt_rn_f16x2_f32_25;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_25) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[12] = _cvt_rn_f16x2_f32_25;
                float _shfl_xor_sync_26 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_26;
                uint32_t _cvt_rn_f16x2_f32_27;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_27) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[13] = _cvt_rn_f16x2_f32_27;
                float _shfl_xor_sync_28 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_28;
                uint32_t _cvt_rn_f16x2_f32_29;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_29) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[14] = _cvt_rn_f16x2_f32_29;
                float _shfl_xor_sync_30 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_30;
                uint32_t _cvt_rn_f16x2_f32_31;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_31) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[15] = _cvt_rn_f16x2_f32_31;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_32 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_32;
                uint32_t _cvt_rn_f16x2_f32_33;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_33) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[16] = _cvt_rn_f16x2_f32_33;
                float _shfl_xor_sync_34 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_34;
                uint32_t _cvt_rn_f16x2_f32_35;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_35) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[17] = _cvt_rn_f16x2_f32_35;
                float _shfl_xor_sync_36 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_36;
                uint32_t _cvt_rn_f16x2_f32_37;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_37) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[18] = _cvt_rn_f16x2_f32_37;
                float _shfl_xor_sync_38 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_38;
                uint32_t _cvt_rn_f16x2_f32_39;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_39) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[19] = _cvt_rn_f16x2_f32_39;
                float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_40;
                uint32_t _cvt_rn_f16x2_f32_41;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_41) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[20] = _cvt_rn_f16x2_f32_41;
                float _shfl_xor_sync_42 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_42;
                uint32_t _cvt_rn_f16x2_f32_43;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_43) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[21] = _cvt_rn_f16x2_f32_43;
                float _shfl_xor_sync_44 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_44;
                uint32_t _cvt_rn_f16x2_f32_45;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_45) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[22] = _cvt_rn_f16x2_f32_45;
                float _shfl_xor_sync_46 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_46;
                uint32_t _cvt_rn_f16x2_f32_47;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_47) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[23] = _cvt_rn_f16x2_f32_47;
                float _shfl_xor_sync_48 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_48;
                uint32_t _cvt_rn_f16x2_f32_49;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_49) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[24] = _cvt_rn_f16x2_f32_49;
                float _shfl_xor_sync_50 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_50;
                uint32_t _cvt_rn_f16x2_f32_51;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_51) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[25] = _cvt_rn_f16x2_f32_51;
                float _shfl_xor_sync_52 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_52;
                uint32_t _cvt_rn_f16x2_f32_53;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_53) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[26] = _cvt_rn_f16x2_f32_53;
                float _shfl_xor_sync_54 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_54;
                uint32_t _cvt_rn_f16x2_f32_55;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_55) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[27] = _cvt_rn_f16x2_f32_55;
                float _shfl_xor_sync_56 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_56;
                uint32_t _cvt_rn_f16x2_f32_57;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_57) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[28] = _cvt_rn_f16x2_f32_57;
                float _shfl_xor_sync_58 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_58;
                uint32_t _cvt_rn_f16x2_f32_59;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_59) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[29] = _cvt_rn_f16x2_f32_59;
                float _shfl_xor_sync_60 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_60;
                uint32_t _cvt_rn_f16x2_f32_61;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_61) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[30] = _cvt_rn_f16x2_f32_61;
                float _shfl_xor_sync_62 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_62;
                uint32_t _cvt_rn_f16x2_f32_63;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_63) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[31] = _cvt_rn_f16x2_f32_63;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 64));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_64 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_64;
                uint32_t _cvt_rn_f16x2_f32_65;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_65) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[32] = _cvt_rn_f16x2_f32_65;
                float _shfl_xor_sync_66 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_66;
                uint32_t _cvt_rn_f16x2_f32_67;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_67) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[33] = _cvt_rn_f16x2_f32_67;
                float _shfl_xor_sync_68 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_68;
                uint32_t _cvt_rn_f16x2_f32_69;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_69) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[34] = _cvt_rn_f16x2_f32_69;
                float _shfl_xor_sync_70 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_70;
                uint32_t _cvt_rn_f16x2_f32_71;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_71) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[35] = _cvt_rn_f16x2_f32_71;
                float _shfl_xor_sync_72 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_72;
                uint32_t _cvt_rn_f16x2_f32_73;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_73) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[36] = _cvt_rn_f16x2_f32_73;
                float _shfl_xor_sync_74 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_74;
                uint32_t _cvt_rn_f16x2_f32_75;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_75) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[37] = _cvt_rn_f16x2_f32_75;
                float _shfl_xor_sync_76 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_76;
                uint32_t _cvt_rn_f16x2_f32_77;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_77) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[38] = _cvt_rn_f16x2_f32_77;
                float _shfl_xor_sync_78 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_78;
                uint32_t _cvt_rn_f16x2_f32_79;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_79) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[39] = _cvt_rn_f16x2_f32_79;
                float _shfl_xor_sync_80 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_80;
                uint32_t _cvt_rn_f16x2_f32_81;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_81) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[40] = _cvt_rn_f16x2_f32_81;
                float _shfl_xor_sync_82 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_82;
                uint32_t _cvt_rn_f16x2_f32_83;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_83) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[41] = _cvt_rn_f16x2_f32_83;
                float _shfl_xor_sync_84 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_84;
                uint32_t _cvt_rn_f16x2_f32_85;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_85) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[42] = _cvt_rn_f16x2_f32_85;
                float _shfl_xor_sync_86 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_86;
                uint32_t _cvt_rn_f16x2_f32_87;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_87) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[43] = _cvt_rn_f16x2_f32_87;
                float _shfl_xor_sync_88 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_88;
                uint32_t _cvt_rn_f16x2_f32_89;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_89) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[44] = _cvt_rn_f16x2_f32_89;
                float _shfl_xor_sync_90 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_90;
                uint32_t _cvt_rn_f16x2_f32_91;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_91) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[45] = _cvt_rn_f16x2_f32_91;
                float _shfl_xor_sync_92 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_92;
                uint32_t _cvt_rn_f16x2_f32_93;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_93) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[46] = _cvt_rn_f16x2_f32_93;
                float _shfl_xor_sync_94 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_94;
                uint32_t _cvt_rn_f16x2_f32_95;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_95) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[47] = _cvt_rn_f16x2_f32_95;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 96));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_96 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_96;
                uint32_t _cvt_rn_f16x2_f32_97;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_97) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[48] = _cvt_rn_f16x2_f32_97;
                float _shfl_xor_sync_98 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_98;
                uint32_t _cvt_rn_f16x2_f32_99;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_99) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[49] = _cvt_rn_f16x2_f32_99;
                float _shfl_xor_sync_100 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_100;
                uint32_t _cvt_rn_f16x2_f32_101;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_101) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[50] = _cvt_rn_f16x2_f32_101;
                float _shfl_xor_sync_102 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_102;
                uint32_t _cvt_rn_f16x2_f32_103;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_103) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[51] = _cvt_rn_f16x2_f32_103;
                float _shfl_xor_sync_104 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_104;
                uint32_t _cvt_rn_f16x2_f32_105;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_105) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[52] = _cvt_rn_f16x2_f32_105;
                float _shfl_xor_sync_106 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_106;
                uint32_t _cvt_rn_f16x2_f32_107;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_107) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[53] = _cvt_rn_f16x2_f32_107;
                float _shfl_xor_sync_108 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_108;
                uint32_t _cvt_rn_f16x2_f32_109;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_109) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[54] = _cvt_rn_f16x2_f32_109;
                float _shfl_xor_sync_110 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_110;
                uint32_t _cvt_rn_f16x2_f32_111;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_111) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[55] = _cvt_rn_f16x2_f32_111;
                float _shfl_xor_sync_112 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_112;
                uint32_t _cvt_rn_f16x2_f32_113;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_113) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[56] = _cvt_rn_f16x2_f32_113;
                float _shfl_xor_sync_114 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_114;
                uint32_t _cvt_rn_f16x2_f32_115;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_115) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[57] = _cvt_rn_f16x2_f32_115;
                float _shfl_xor_sync_116 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_116;
                uint32_t _cvt_rn_f16x2_f32_117;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_117) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[58] = _cvt_rn_f16x2_f32_117;
                float _shfl_xor_sync_118 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_118;
                uint32_t _cvt_rn_f16x2_f32_119;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_119) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[59] = _cvt_rn_f16x2_f32_119;
                float _shfl_xor_sync_120 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_120;
                uint32_t _cvt_rn_f16x2_f32_121;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_121) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[60] = _cvt_rn_f16x2_f32_121;
                float _shfl_xor_sync_122 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_122;
                uint32_t _cvt_rn_f16x2_f32_123;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_123) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[61] = _cvt_rn_f16x2_f32_123;
                float _shfl_xor_sync_124 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_124;
                uint32_t _cvt_rn_f16x2_f32_125;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_125) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[62] = _cvt_rn_f16x2_f32_125;
                float _shfl_xor_sync_126 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_126;
                uint32_t _cvt_rn_f16x2_f32_127;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_127) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[63] = _cvt_rn_f16x2_f32_127;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 128));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_128 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_128;
                uint32_t _cvt_rn_f16x2_f32_129;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_129) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[64] = _cvt_rn_f16x2_f32_129;
                float _shfl_xor_sync_130 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_130;
                uint32_t _cvt_rn_f16x2_f32_131;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_131) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[65] = _cvt_rn_f16x2_f32_131;
                float _shfl_xor_sync_132 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_132;
                uint32_t _cvt_rn_f16x2_f32_133;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_133) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[66] = _cvt_rn_f16x2_f32_133;
                float _shfl_xor_sync_134 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_134;
                uint32_t _cvt_rn_f16x2_f32_135;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_135) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[67] = _cvt_rn_f16x2_f32_135;
                float _shfl_xor_sync_136 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_136;
                uint32_t _cvt_rn_f16x2_f32_137;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_137) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[68] = _cvt_rn_f16x2_f32_137;
                float _shfl_xor_sync_138 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_138;
                uint32_t _cvt_rn_f16x2_f32_139;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_139) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[69] = _cvt_rn_f16x2_f32_139;
                float _shfl_xor_sync_140 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_140;
                uint32_t _cvt_rn_f16x2_f32_141;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_141) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[70] = _cvt_rn_f16x2_f32_141;
                float _shfl_xor_sync_142 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_142;
                uint32_t _cvt_rn_f16x2_f32_143;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_143) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[71] = _cvt_rn_f16x2_f32_143;
                float _shfl_xor_sync_144 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_144;
                uint32_t _cvt_rn_f16x2_f32_145;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_145) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[72] = _cvt_rn_f16x2_f32_145;
                float _shfl_xor_sync_146 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_146;
                uint32_t _cvt_rn_f16x2_f32_147;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_147) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[73] = _cvt_rn_f16x2_f32_147;
                float _shfl_xor_sync_148 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_148;
                uint32_t _cvt_rn_f16x2_f32_149;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_149) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[74] = _cvt_rn_f16x2_f32_149;
                float _shfl_xor_sync_150 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_150;
                uint32_t _cvt_rn_f16x2_f32_151;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_151) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[75] = _cvt_rn_f16x2_f32_151;
                float _shfl_xor_sync_152 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_152;
                uint32_t _cvt_rn_f16x2_f32_153;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_153) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[76] = _cvt_rn_f16x2_f32_153;
                float _shfl_xor_sync_154 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_154;
                uint32_t _cvt_rn_f16x2_f32_155;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_155) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[77] = _cvt_rn_f16x2_f32_155;
                float _shfl_xor_sync_156 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_156;
                uint32_t _cvt_rn_f16x2_f32_157;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_157) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[78] = _cvt_rn_f16x2_f32_157;
                float _shfl_xor_sync_158 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_158;
                uint32_t _cvt_rn_f16x2_f32_159;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_159) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[79] = _cvt_rn_f16x2_f32_159;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 160));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_160 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_160;
                uint32_t _cvt_rn_f16x2_f32_161;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_161) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[80] = _cvt_rn_f16x2_f32_161;
                float _shfl_xor_sync_162 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_162;
                uint32_t _cvt_rn_f16x2_f32_163;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_163) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[81] = _cvt_rn_f16x2_f32_163;
                float _shfl_xor_sync_164 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_164;
                uint32_t _cvt_rn_f16x2_f32_165;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_165) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[82] = _cvt_rn_f16x2_f32_165;
                float _shfl_xor_sync_166 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_166;
                uint32_t _cvt_rn_f16x2_f32_167;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_167) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[83] = _cvt_rn_f16x2_f32_167;
                float _shfl_xor_sync_168 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_168;
                uint32_t _cvt_rn_f16x2_f32_169;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_169) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[84] = _cvt_rn_f16x2_f32_169;
                float _shfl_xor_sync_170 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_170;
                uint32_t _cvt_rn_f16x2_f32_171;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_171) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[85] = _cvt_rn_f16x2_f32_171;
                float _shfl_xor_sync_172 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_172;
                uint32_t _cvt_rn_f16x2_f32_173;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_173) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[86] = _cvt_rn_f16x2_f32_173;
                float _shfl_xor_sync_174 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_174;
                uint32_t _cvt_rn_f16x2_f32_175;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_175) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[87] = _cvt_rn_f16x2_f32_175;
                float _shfl_xor_sync_176 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_176;
                uint32_t _cvt_rn_f16x2_f32_177;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_177) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[88] = _cvt_rn_f16x2_f32_177;
                float _shfl_xor_sync_178 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_178;
                uint32_t _cvt_rn_f16x2_f32_179;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_179) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[89] = _cvt_rn_f16x2_f32_179;
                float _shfl_xor_sync_180 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_180;
                uint32_t _cvt_rn_f16x2_f32_181;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_181) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[90] = _cvt_rn_f16x2_f32_181;
                float _shfl_xor_sync_182 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_182;
                uint32_t _cvt_rn_f16x2_f32_183;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_183) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[91] = _cvt_rn_f16x2_f32_183;
                float _shfl_xor_sync_184 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_184;
                uint32_t _cvt_rn_f16x2_f32_185;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_185) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[92] = _cvt_rn_f16x2_f32_185;
                float _shfl_xor_sync_186 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_186;
                uint32_t _cvt_rn_f16x2_f32_187;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_187) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[93] = _cvt_rn_f16x2_f32_187;
                float _shfl_xor_sync_188 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_188;
                uint32_t _cvt_rn_f16x2_f32_189;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_189) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[94] = _cvt_rn_f16x2_f32_189;
                float _shfl_xor_sync_190 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_190;
                uint32_t _cvt_rn_f16x2_f32_191;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_191) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[95] = _cvt_rn_f16x2_f32_191;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 192));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float _shfl_xor_sync_192 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_192;
                uint32_t _cvt_rn_f16x2_f32_193;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_193) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[96] = _cvt_rn_f16x2_f32_193;
                float _shfl_xor_sync_194 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_194;
                uint32_t _cvt_rn_f16x2_f32_195;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_195) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[97] = _cvt_rn_f16x2_f32_195;
                float _shfl_xor_sync_196 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_196;
                uint32_t _cvt_rn_f16x2_f32_197;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_197) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[98] = _cvt_rn_f16x2_f32_197;
                float _shfl_xor_sync_198 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_198;
                uint32_t _cvt_rn_f16x2_f32_199;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_199) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[99] = _cvt_rn_f16x2_f32_199;
                float _shfl_xor_sync_200 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_200;
                uint32_t _cvt_rn_f16x2_f32_201;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_201) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[100] = _cvt_rn_f16x2_f32_201;
                float _shfl_xor_sync_202 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_202;
                uint32_t _cvt_rn_f16x2_f32_203;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_203) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[101] = _cvt_rn_f16x2_f32_203;
                float _shfl_xor_sync_204 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_204;
                uint32_t _cvt_rn_f16x2_f32_205;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_205) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[102] = _cvt_rn_f16x2_f32_205;
                float _shfl_xor_sync_206 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_206;
                uint32_t _cvt_rn_f16x2_f32_207;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_207) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[103] = _cvt_rn_f16x2_f32_207;
                float _shfl_xor_sync_208 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_208;
                uint32_t _cvt_rn_f16x2_f32_209;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_209) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[104] = _cvt_rn_f16x2_f32_209;
                float _shfl_xor_sync_210 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_210;
                uint32_t _cvt_rn_f16x2_f32_211;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_211) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[105] = _cvt_rn_f16x2_f32_211;
                float _shfl_xor_sync_212 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_212;
                uint32_t _cvt_rn_f16x2_f32_213;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_213) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[106] = _cvt_rn_f16x2_f32_213;
                float _shfl_xor_sync_214 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_214;
                uint32_t _cvt_rn_f16x2_f32_215;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_215) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[107] = _cvt_rn_f16x2_f32_215;
                float _shfl_xor_sync_216 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_216;
                uint32_t _cvt_rn_f16x2_f32_217;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_217) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[108] = _cvt_rn_f16x2_f32_217;
                float _shfl_xor_sync_218 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_218;
                uint32_t _cvt_rn_f16x2_f32_219;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_219) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[109] = _cvt_rn_f16x2_f32_219;
                float _shfl_xor_sync_220 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_220;
                uint32_t _cvt_rn_f16x2_f32_221;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_221) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[110] = _cvt_rn_f16x2_f32_221;
                float _shfl_xor_sync_222 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_222;
                uint32_t _cvt_rn_f16x2_f32_223;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_223) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[111] = _cvt_rn_f16x2_f32_223;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 224));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(acc_empty_addr), "r"(0) : "memory");
                }
                float _shfl_xor_sync_224 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[0] : accum[1]), 1);
                xch[0] = _shfl_xor_sync_224;
                uint32_t _cvt_rn_f16x2_f32_225;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_225) : "f"(((odd != 0) ? accum[1] : xch[0]) * scale), "f"(((odd != 0) ? xch[0] : accum[0]) * scale));
                words[112] = _cvt_rn_f16x2_f32_225;
                float _shfl_xor_sync_226 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[2] : accum[3]), 1);
                xch[1] = _shfl_xor_sync_226;
                uint32_t _cvt_rn_f16x2_f32_227;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_227) : "f"(((odd != 0) ? accum[3] : xch[1]) * scale), "f"(((odd != 0) ? xch[1] : accum[2]) * scale));
                words[113] = _cvt_rn_f16x2_f32_227;
                float _shfl_xor_sync_228 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[4] : accum[5]), 1);
                xch[2] = _shfl_xor_sync_228;
                uint32_t _cvt_rn_f16x2_f32_229;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_229) : "f"(((odd != 0) ? accum[5] : xch[2]) * scale), "f"(((odd != 0) ? xch[2] : accum[4]) * scale));
                words[114] = _cvt_rn_f16x2_f32_229;
                float _shfl_xor_sync_230 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[6] : accum[7]), 1);
                xch[3] = _shfl_xor_sync_230;
                uint32_t _cvt_rn_f16x2_f32_231;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_231) : "f"(((odd != 0) ? accum[7] : xch[3]) * scale), "f"(((odd != 0) ? xch[3] : accum[6]) * scale));
                words[115] = _cvt_rn_f16x2_f32_231;
                float _shfl_xor_sync_232 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[8] : accum[9]), 1);
                xch[4] = _shfl_xor_sync_232;
                uint32_t _cvt_rn_f16x2_f32_233;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_233) : "f"(((odd != 0) ? accum[9] : xch[4]) * scale), "f"(((odd != 0) ? xch[4] : accum[8]) * scale));
                words[116] = _cvt_rn_f16x2_f32_233;
                float _shfl_xor_sync_234 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[10] : accum[11]), 1);
                xch[5] = _shfl_xor_sync_234;
                uint32_t _cvt_rn_f16x2_f32_235;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_235) : "f"(((odd != 0) ? accum[11] : xch[5]) * scale), "f"(((odd != 0) ? xch[5] : accum[10]) * scale));
                words[117] = _cvt_rn_f16x2_f32_235;
                float _shfl_xor_sync_236 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[12] : accum[13]), 1);
                xch[6] = _shfl_xor_sync_236;
                uint32_t _cvt_rn_f16x2_f32_237;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_237) : "f"(((odd != 0) ? accum[13] : xch[6]) * scale), "f"(((odd != 0) ? xch[6] : accum[12]) * scale));
                words[118] = _cvt_rn_f16x2_f32_237;
                float _shfl_xor_sync_238 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[14] : accum[15]), 1);
                xch[7] = _shfl_xor_sync_238;
                uint32_t _cvt_rn_f16x2_f32_239;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_239) : "f"(((odd != 0) ? accum[15] : xch[7]) * scale), "f"(((odd != 0) ? xch[7] : accum[14]) * scale));
                words[119] = _cvt_rn_f16x2_f32_239;
                float _shfl_xor_sync_240 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[16] : accum[17]), 1);
                xch[8] = _shfl_xor_sync_240;
                uint32_t _cvt_rn_f16x2_f32_241;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_241) : "f"(((odd != 0) ? accum[17] : xch[8]) * scale), "f"(((odd != 0) ? xch[8] : accum[16]) * scale));
                words[120] = _cvt_rn_f16x2_f32_241;
                float _shfl_xor_sync_242 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[18] : accum[19]), 1);
                xch[9] = _shfl_xor_sync_242;
                uint32_t _cvt_rn_f16x2_f32_243;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_243) : "f"(((odd != 0) ? accum[19] : xch[9]) * scale), "f"(((odd != 0) ? xch[9] : accum[18]) * scale));
                words[121] = _cvt_rn_f16x2_f32_243;
                float _shfl_xor_sync_244 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[20] : accum[21]), 1);
                xch[10] = _shfl_xor_sync_244;
                uint32_t _cvt_rn_f16x2_f32_245;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_245) : "f"(((odd != 0) ? accum[21] : xch[10]) * scale), "f"(((odd != 0) ? xch[10] : accum[20]) * scale));
                words[122] = _cvt_rn_f16x2_f32_245;
                float _shfl_xor_sync_246 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[22] : accum[23]), 1);
                xch[11] = _shfl_xor_sync_246;
                uint32_t _cvt_rn_f16x2_f32_247;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_247) : "f"(((odd != 0) ? accum[23] : xch[11]) * scale), "f"(((odd != 0) ? xch[11] : accum[22]) * scale));
                words[123] = _cvt_rn_f16x2_f32_247;
                float _shfl_xor_sync_248 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[24] : accum[25]), 1);
                xch[12] = _shfl_xor_sync_248;
                uint32_t _cvt_rn_f16x2_f32_249;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_249) : "f"(((odd != 0) ? accum[25] : xch[12]) * scale), "f"(((odd != 0) ? xch[12] : accum[24]) * scale));
                words[124] = _cvt_rn_f16x2_f32_249;
                float _shfl_xor_sync_250 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[26] : accum[27]), 1);
                xch[13] = _shfl_xor_sync_250;
                uint32_t _cvt_rn_f16x2_f32_251;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_251) : "f"(((odd != 0) ? accum[27] : xch[13]) * scale), "f"(((odd != 0) ? xch[13] : accum[26]) * scale));
                words[125] = _cvt_rn_f16x2_f32_251;
                float _shfl_xor_sync_252 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[28] : accum[29]), 1);
                xch[14] = _shfl_xor_sync_252;
                uint32_t _cvt_rn_f16x2_f32_253;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_253) : "f"(((odd != 0) ? accum[29] : xch[14]) * scale), "f"(((odd != 0) ? xch[14] : accum[28]) * scale));
                words[126] = _cvt_rn_f16x2_f32_253;
                float _shfl_xor_sync_254 = __shfl_xor_sync(0xFFFFFFFF, ((odd != 0) ? accum[30] : accum[31]), 1);
                xch[15] = _shfl_xor_sync_254;
                uint32_t _cvt_rn_f16x2_f32_255;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_255) : "f"(((odd != 0) ? accum[31] : xch[15]) * scale), "f"(((odd != 0) ? xch[15] : accum[30]) * scale));
                words[127] = _cvt_rn_f16x2_f32_255;
                _phase_acc_full ^= 1;
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + odd) * 12288 + n_pair)), "r"(words[(0) + 0]), "r"((unsigned int)(m_tile_1 * 256 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 2 + odd) * 12288 + n_pair)), "r"(words[(1) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 4 + odd) * 12288 + n_pair)), "r"(words[(2) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 6 + odd) * 12288 + n_pair)), "r"(words[(3) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 8 + odd) * 12288 + n_pair)), "r"(words[(4) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 10 + odd) * 12288 + n_pair)), "r"(words[(5) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 12 + odd) * 12288 + n_pair)), "r"(words[(6) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 14 + odd) * 12288 + n_pair)), "r"(words[(7) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 16 + odd) * 12288 + n_pair)), "r"(words[(8) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 18 + odd) * 12288 + n_pair)), "r"(words[(9) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 20 + odd) * 12288 + n_pair)), "r"(words[(10) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 22 + odd) * 12288 + n_pair)), "r"(words[(11) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 24 + odd) * 12288 + n_pair)), "r"(words[(12) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 26 + odd) * 12288 + n_pair)), "r"(words[(13) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 28 + odd) * 12288 + n_pair)), "r"(words[(14) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 30 + odd) * 12288 + n_pair)), "r"(words[(15) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + odd) * 12288 + n_pair)), "r"(words[(16) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 2 + odd) * 12288 + n_pair)), "r"(words[(17) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 4 + odd) * 12288 + n_pair)), "r"(words[(18) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 6 + odd) * 12288 + n_pair)), "r"(words[(19) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 8 + odd) * 12288 + n_pair)), "r"(words[(20) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 10 + odd) * 12288 + n_pair)), "r"(words[(21) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 12 + odd) * 12288 + n_pair)), "r"(words[(22) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 14 + odd) * 12288 + n_pair)), "r"(words[(23) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 16 + odd) * 12288 + n_pair)), "r"(words[(24) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 18 + odd) * 12288 + n_pair)), "r"(words[(25) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 20 + odd) * 12288 + n_pair)), "r"(words[(26) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 22 + odd) * 12288 + n_pair)), "r"(words[(27) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 24 + odd) * 12288 + n_pair)), "r"(words[(28) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 26 + odd) * 12288 + n_pair)), "r"(words[(29) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 28 + odd) * 12288 + n_pair)), "r"(words[(30) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 32 + 30 + odd) * 12288 + n_pair)), "r"(words[(31) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 32 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + odd) * 12288 + n_pair)), "r"(words[(32) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 2 + odd) * 12288 + n_pair)), "r"(words[(33) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 4 + odd) * 12288 + n_pair)), "r"(words[(34) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 6 + odd) * 12288 + n_pair)), "r"(words[(35) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 8 + odd) * 12288 + n_pair)), "r"(words[(36) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 10 + odd) * 12288 + n_pair)), "r"(words[(37) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 12 + odd) * 12288 + n_pair)), "r"(words[(38) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 14 + odd) * 12288 + n_pair)), "r"(words[(39) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 16 + odd) * 12288 + n_pair)), "r"(words[(40) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 18 + odd) * 12288 + n_pair)), "r"(words[(41) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 20 + odd) * 12288 + n_pair)), "r"(words[(42) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 22 + odd) * 12288 + n_pair)), "r"(words[(43) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 24 + odd) * 12288 + n_pair)), "r"(words[(44) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 26 + odd) * 12288 + n_pair)), "r"(words[(45) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 28 + odd) * 12288 + n_pair)), "r"(words[(46) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 64 + 30 + odd) * 12288 + n_pair)), "r"(words[(47) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 64 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + odd) * 12288 + n_pair)), "r"(words[(48) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 2 + odd) * 12288 + n_pair)), "r"(words[(49) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 4 + odd) * 12288 + n_pair)), "r"(words[(50) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 6 + odd) * 12288 + n_pair)), "r"(words[(51) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 8 + odd) * 12288 + n_pair)), "r"(words[(52) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 10 + odd) * 12288 + n_pair)), "r"(words[(53) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 12 + odd) * 12288 + n_pair)), "r"(words[(54) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 14 + odd) * 12288 + n_pair)), "r"(words[(55) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 16 + odd) * 12288 + n_pair)), "r"(words[(56) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 18 + odd) * 12288 + n_pair)), "r"(words[(57) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 20 + odd) * 12288 + n_pair)), "r"(words[(58) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 22 + odd) * 12288 + n_pair)), "r"(words[(59) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 24 + odd) * 12288 + n_pair)), "r"(words[(60) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 26 + odd) * 12288 + n_pair)), "r"(words[(61) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 28 + odd) * 12288 + n_pair)), "r"(words[(62) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 96 + 30 + odd) * 12288 + n_pair)), "r"(words[(63) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 96 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + odd) * 12288 + n_pair)), "r"(words[(64) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 2 + odd) * 12288 + n_pair)), "r"(words[(65) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 4 + odd) * 12288 + n_pair)), "r"(words[(66) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 6 + odd) * 12288 + n_pair)), "r"(words[(67) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 8 + odd) * 12288 + n_pair)), "r"(words[(68) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 10 + odd) * 12288 + n_pair)), "r"(words[(69) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 12 + odd) * 12288 + n_pair)), "r"(words[(70) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 14 + odd) * 12288 + n_pair)), "r"(words[(71) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 16 + odd) * 12288 + n_pair)), "r"(words[(72) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 18 + odd) * 12288 + n_pair)), "r"(words[(73) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 20 + odd) * 12288 + n_pair)), "r"(words[(74) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 22 + odd) * 12288 + n_pair)), "r"(words[(75) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 24 + odd) * 12288 + n_pair)), "r"(words[(76) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 26 + odd) * 12288 + n_pair)), "r"(words[(77) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 28 + odd) * 12288 + n_pair)), "r"(words[(78) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 128 + 30 + odd) * 12288 + n_pair)), "r"(words[(79) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 128 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + odd) * 12288 + n_pair)), "r"(words[(80) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 2 + odd) * 12288 + n_pair)), "r"(words[(81) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 4 + odd) * 12288 + n_pair)), "r"(words[(82) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 6 + odd) * 12288 + n_pair)), "r"(words[(83) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 8 + odd) * 12288 + n_pair)), "r"(words[(84) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 10 + odd) * 12288 + n_pair)), "r"(words[(85) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 12 + odd) * 12288 + n_pair)), "r"(words[(86) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 14 + odd) * 12288 + n_pair)), "r"(words[(87) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 16 + odd) * 12288 + n_pair)), "r"(words[(88) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 18 + odd) * 12288 + n_pair)), "r"(words[(89) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 20 + odd) * 12288 + n_pair)), "r"(words[(90) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 22 + odd) * 12288 + n_pair)), "r"(words[(91) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 24 + odd) * 12288 + n_pair)), "r"(words[(92) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 26 + odd) * 12288 + n_pair)), "r"(words[(93) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 28 + odd) * 12288 + n_pair)), "r"(words[(94) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 160 + 30 + odd) * 12288 + n_pair)), "r"(words[(95) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 160 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + odd) * 12288 + n_pair)), "r"(words[(96) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 2 + odd) * 12288 + n_pair)), "r"(words[(97) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 4 + odd) * 12288 + n_pair)), "r"(words[(98) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 6 + odd) * 12288 + n_pair)), "r"(words[(99) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 8 + odd) * 12288 + n_pair)), "r"(words[(100) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 10 + odd) * 12288 + n_pair)), "r"(words[(101) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 12 + odd) * 12288 + n_pair)), "r"(words[(102) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 14 + odd) * 12288 + n_pair)), "r"(words[(103) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 16 + odd) * 12288 + n_pair)), "r"(words[(104) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 18 + odd) * 12288 + n_pair)), "r"(words[(105) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 20 + odd) * 12288 + n_pair)), "r"(words[(106) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 22 + odd) * 12288 + n_pair)), "r"(words[(107) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 24 + odd) * 12288 + n_pair)), "r"(words[(108) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 26 + odd) * 12288 + n_pair)), "r"(words[(109) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 28 + odd) * 12288 + n_pair)), "r"(words[(110) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 192 + 30 + odd) * 12288 + n_pair)), "r"(words[(111) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 192 + 30 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + odd) * 12288 + n_pair)), "r"(words[(112) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 2 + odd) * 12288 + n_pair)), "r"(words[(113) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 2 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 4 + odd) * 12288 + n_pair)), "r"(words[(114) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 4 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 6 + odd) * 12288 + n_pair)), "r"(words[(115) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 6 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 8 + odd) * 12288 + n_pair)), "r"(words[(116) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 8 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 10 + odd) * 12288 + n_pair)), "r"(words[(117) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 10 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 12 + odd) * 12288 + n_pair)), "r"(words[(118) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 12 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 14 + odd) * 12288 + n_pair)), "r"(words[(119) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 14 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 16 + odd) * 12288 + n_pair)), "r"(words[(120) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 16 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 18 + odd) * 12288 + n_pair)), "r"(words[(121) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 18 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 20 + odd) * 12288 + n_pair)), "r"(words[(122) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 20 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 22 + odd) * 12288 + n_pair)), "r"(words[(123) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 22 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 24 + odd) * 12288 + n_pair)), "r"(words[(124) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 24 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 26 + odd) * 12288 + n_pair)), "r"(words[(125) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 26 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 28 + odd) * 12288 + n_pair)), "r"(words[(126) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 28 + odd < M)) : "memory");
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b32 [%0], %1; }" :: "l"(y + ((m_tile_1 * 256 + 224 + 30 + odd) * 12288 + n_pair)), "r"(words[(127) + 0]), "r"((unsigned int)(m_tile_1 * 256 + 224 + 30 + odd < M)) : "memory");
            }
        }
    }

    // Kernel teardown ops
    asm volatile("tcgen05.fence::before_thread_sync;");
    __syncthreads();
    if (warp == 1) {
        asm volatile("tcgen05.fence::after_thread_sync;");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(0), "r"(512));
    }

    // Cleanup
}

} // extern "C"
