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





__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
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


__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(256, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_ddtree_round_a8403f27c8b266c4547c(const __grid_constant__ CUtensorMap X, uint8_t* __restrict__ SX, const __grid_constant__ CUtensorMap W_gate, uint8_t* __restrict__ SW_gate, const __grid_constant__ CUtensorMap W_up, uint8_t* __restrict__ SW_up, unsigned int* __restrict__ packed, uint8_t* __restrict__ sf, float* __restrict__ layer_gx, float* __restrict__ layer_gw, int M, int slot, int layer)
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
    uint8_t* X_stage = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int X_addr = smem + 1024;
    uint8_t* W_stage = reinterpret_cast<uint8_t*>(smem_raw + 82944);
    const int W_addr = smem + 82944;
    uint8_t* SX_stage = reinterpret_cast<uint8_t*>(smem_raw + 164864);
    const int SX_addr = smem + 164864;
    uint8_t* SW_stage = reinterpret_cast<uint8_t*>(smem_raw + 175104);
    const int SW_addr = smem + 175104;
    uint8_t* _rsx = reinterpret_cast<uint8_t*>(smem_raw + 195584);
    const int RSX_addr = smem + 195584;
    uint8_t* _rsw = reinterpret_cast<uint8_t*>(smem_raw + 203776);
    const int RSW_addr = smem + 203776;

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
    int tiles = m_tiles * 136;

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
                int group = tile / 1088;
                int group_m_tiles = ((8) < (m_tiles - group * 8) ? (8) : (m_tiles - group * 8));
                int f_tile = (tile - group * 1088) / group_m_tiles;
                int m_tile = tile - group * 1088 - f_tile * group_m_tiles + group * 8;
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
                            :: "r"(X_addr + load_stage * 16384), "l"((&X)), "r"(kt * 128), "r"(m_tile * 256 + v * 128),
                               "r"(((full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "l"(0x14F0000000000000ULL) : "memory");
                        if (v == 0) {
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(W_addr + load_stage * 16384), "l"((&W_gate)), "r"(kt * 128), "r"(f_tile * 128), "r"(slot),
                                   "r"(((full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        } else {
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                                " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                                :: "r"(W_addr + load_stage * 16384), "l"((&W_up)), "r"(kt * 128), "r"(f_tile * 128), "r"(slot),
                                   "r"(((full_addr + (load_stage) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        }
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
                        tcgen05_cp_32x128b_warpx4_cta2_leader(tmem_sfa + mma_stage * 16, make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 128)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfa + mma_stage * 16 + 4), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 128 + 32)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfa + mma_stage * 16 + 8), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 128 + 64)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfa + mma_stage * 16 + 12), make_sf_cp_desc_lo_sbo128((((SX_addr) >> 4) + (mma_stage) * 128 + 96)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader(tmem_sfb + mma_stage * 32, make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 4), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 32)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 8), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 64)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 12), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 96)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 16), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 128)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 20), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 160)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 24), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 192)), _elected_0);
                        tcgen05_cp_32x128b_warpx4_cta2_leader((tmem_sfb + mma_stage * 32 + 28), make_sf_cp_desc_lo_sbo128((((SW_addr) >> 4) + (mma_stage) * 256 + 224)), _elected_0);
                        int _smem_desc_lo_1 = (((X_addr) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_2 = (((W_addr) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_1) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_2) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + sfa_col + 0, tmem_sfb + sfb_col + 0, ((init_flag) ? 0 : 1), _elected_0);
                        }
                        int _smem_desc_lo_3 = (((X_addr + 32) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_4 = (((W_addr + 32) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_3) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_4) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + (sfa_col + 4) + 0, tmem_sfb + (sfb_col + 8) + 0, 1, _elected_0);
                        }
                        int _smem_desc_lo_5 = (((X_addr + 64) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_6 = (((W_addr + 64) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        {
                            uint64_t a_desc = ((uint64_t)(uint32_t)_smem_desc_lo_5) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)(uint32_t)_smem_desc_lo_6) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf4nvf4_bs_cta2_leader(tmem_acc, a_desc + 0, b_desc + 0,
                                0x10400480U, tmem_sfa + (sfa_col + 8) + 0, tmem_sfb + (sfb_col + 16) + 0, 1, _elected_0);
                        }
                        int _smem_desc_lo_7 = (((X_addr + 96) >> 4) & 0x3FFF) + (mma_stage) * 1024;
                        int _smem_desc_lo_8 = (((W_addr + 96) >> 4) & 0x3FFF) + (mma_stage) * 1024;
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
    // ---- Role: sx_warp ----
    if (warp == 2) {
        { // sx_warp_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int sx_stage = 0;
            alignas(8) unsigned int sx_regs[64];
            if (first < tiles) {
                int group_1 = first / 1088;
                int group_m_tiles_1 = ((8) < (m_tiles - group_1 * 8) ? (8) : (m_tiles - group_1 * 8));
                int f_tile_1 = (first - group_1 * 1088) / group_m_tiles_1;
                int q = lane % 4;
                int r_0 = lane / 4;
                unsigned int dst_0 = RSX_addr + (unsigned int)(r_0 * 64 + (q ^ r_0 >> 1 & 3) * 16);
                int _min_0 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_0) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_0) : (M - 1));
                int row_0 = ((1) ? _min_0 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_0);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_0), "l"(SX + (row_0 * 320 + q * 16)));
                int r_1 = 8 + lane / 4;
                unsigned int dst_1 = RSX_addr + (unsigned int)(r_1 * 64 + (q ^ r_1 >> 1 & 3) * 16);
                int _min_1 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_1) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_1) : (M - 1));
                int row_1 = ((1) ? _min_1 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_1);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_1), "l"(SX + (row_1 * 320 + q * 16)));
                int r_2 = 16 + lane / 4;
                unsigned int dst_2 = RSX_addr + (unsigned int)(r_2 * 64 + (q ^ r_2 >> 1 & 3) * 16);
                int _min_2 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_2) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_2) : (M - 1));
                int row_2 = ((1) ? _min_2 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_2);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_2), "l"(SX + (row_2 * 320 + q * 16)));
                int r_3 = 24 + lane / 4;
                unsigned int dst_3 = RSX_addr + (unsigned int)(r_3 * 64 + (q ^ r_3 >> 1 & 3) * 16);
                int _min_3 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_3) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_3) : (M - 1));
                int row_3 = ((1) ? _min_3 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_3);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_3), "l"(SX + (row_3 * 320 + q * 16)));
                int r_4 = 32 + lane / 4;
                unsigned int dst_4 = RSX_addr + (unsigned int)(r_4 * 64 + (q ^ r_4 >> 1 & 3) * 16);
                int _min_4 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_4) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_4) : (M - 1));
                int row_4 = ((1) ? _min_4 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_4);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_4), "l"(SX + (row_4 * 320 + q * 16)));
                int r_5 = 40 + lane / 4;
                unsigned int dst_5 = RSX_addr + (unsigned int)(r_5 * 64 + (q ^ r_5 >> 1 & 3) * 16);
                int _min_5 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_5) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_5) : (M - 1));
                int row_5 = ((1) ? _min_5 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_5);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_5), "l"(SX + (row_5 * 320 + q * 16)));
                int r_6 = 48 + lane / 4;
                unsigned int dst_6 = RSX_addr + (unsigned int)(r_6 * 64 + (q ^ r_6 >> 1 & 3) * 16);
                int _min_6 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_6) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_6) : (M - 1));
                int row_6 = ((1) ? _min_6 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_6);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_6), "l"(SX + (row_6 * 320 + q * 16)));
                int r_7 = 56 + lane / 4;
                unsigned int dst_7 = RSX_addr + (unsigned int)(r_7 * 64 + (q ^ r_7 >> 1 & 3) * 16);
                int _min_7 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_7) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_7) : (M - 1));
                int row_7 = ((1) ? _min_7 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_7);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_7), "l"(SX + (row_7 * 320 + q * 16)));
                int r_8 = 64 + lane / 4;
                unsigned int dst_8 = RSX_addr + (unsigned int)(r_8 * 64 + (q ^ r_8 >> 1 & 3) * 16);
                int _min_8 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_8) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_8) : (M - 1));
                int row_8 = ((1) ? _min_8 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_8);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_8), "l"(SX + (row_8 * 320 + q * 16)));
                int r_9 = 72 + lane / 4;
                unsigned int dst_9 = RSX_addr + (unsigned int)(r_9 * 64 + (q ^ r_9 >> 1 & 3) * 16);
                int _min_9 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_9) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_9) : (M - 1));
                int row_9 = ((1) ? _min_9 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_9);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_9), "l"(SX + (row_9 * 320 + q * 16)));
                int r_10 = 80 + lane / 4;
                unsigned int dst_10 = RSX_addr + (unsigned int)(r_10 * 64 + (q ^ r_10 >> 1 & 3) * 16);
                int _min_10 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_10) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_10) : (M - 1));
                int row_10 = ((1) ? _min_10 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_10);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_10), "l"(SX + (row_10 * 320 + q * 16)));
                int r_11 = 88 + lane / 4;
                unsigned int dst_11 = RSX_addr + (unsigned int)(r_11 * 64 + (q ^ r_11 >> 1 & 3) * 16);
                int _min_11 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_11) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_11) : (M - 1));
                int row_11 = ((1) ? _min_11 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_11);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_11), "l"(SX + (row_11 * 320 + q * 16)));
                int r_12 = 96 + lane / 4;
                unsigned int dst_12 = RSX_addr + (unsigned int)(r_12 * 64 + (q ^ r_12 >> 1 & 3) * 16);
                int _min_12 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_12) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_12) : (M - 1));
                int row_12 = ((1) ? _min_12 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_12);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_12), "l"(SX + (row_12 * 320 + q * 16)));
                int r_13 = 104 + lane / 4;
                unsigned int dst_13 = RSX_addr + (unsigned int)(r_13 * 64 + (q ^ r_13 >> 1 & 3) * 16);
                int _min_13 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_13) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_13) : (M - 1));
                int row_13 = ((1) ? _min_13 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_13);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_13), "l"(SX + (row_13 * 320 + q * 16)));
                int r_14 = 112 + lane / 4;
                unsigned int dst_14 = RSX_addr + (unsigned int)(r_14 * 64 + (q ^ r_14 >> 1 & 3) * 16);
                int _min_14 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_14) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_14) : (M - 1));
                int row_14 = ((1) ? _min_14 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_14);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_14), "l"(SX + (row_14 * 320 + q * 16)));
                int r_15 = 120 + lane / 4;
                unsigned int dst_15 = RSX_addr + (unsigned int)(r_15 * 64 + (q ^ r_15 >> 1 & 3) * 16);
                int _min_15 = (((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_15) < (M - 1) ? ((first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_15) : (M - 1));
                int row_15 = ((1) ? _min_15 : (first - group_1 * 1088 - f_tile_1 * group_m_tiles_1 + group_1 * 8) * 256 + v * 128 + r_15);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_15), "l"(SX + (row_15 * 320 + q * 16)));
                asm volatile("cp.async.commit_group;");
            }
            unsigned int _phase_empty_1 = 1;
            #pragma unroll 1
            for (int tile_2 = first; tile_2 < tiles; tile_2 += step) {
                int group_2 = tile_2 / 1088;
                int group_m_tiles_2 = ((8) < (m_tiles - group_2 * 8) ? (8) : (m_tiles - group_2 * 8));
                int f_tile_2 = (tile_2 - group_2 * 1088) / group_m_tiles_2;
                #pragma unroll 1
                for (int kt0 = 0; kt0 < 20; kt0 += 4) {
                    asm volatile("cp.async.wait_group 0;");
                    __syncwarp();
                    int r_16 = lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(0) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(4) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(8) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(12) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_16 * 64 + (r_16 >> 1 & 3 ^ 3) * 16)));
                    int r_17 = 32 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(16) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(20) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(24) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(28) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_17 * 64 + (r_17 >> 1 & 3 ^ 3) * 16)));
                    int r_18 = 64 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[32])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(32) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[36])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(36) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[40])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(40) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[44])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(44) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_18 * 64 + (r_18 >> 1 & 3 ^ 3) * 16)));
                    int r_19 = 96 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[48])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(48) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[52])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(52) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[56])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(56) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[60])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sx_regs[(60) + 3]))
                        : "r"(RSX_addr + (unsigned int)(r_19 * 64 + (r_19 >> 1 & 3 ^ 3) * 16)));
                    __syncwarp();
                    if (kt0 + 4 < 20) {
                        int q_1 = lane % 4;
                        int r_20 = lane / 4;
                        unsigned int dst_16 = RSX_addr + (unsigned int)(r_20 * 64 + (q_1 ^ r_20 >> 1 & 3) * 16);
                        int _min_16 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_20) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_20) : (M - 1));
                        int row_16 = ((1) ? _min_16 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_20);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_16), "l"(SX + (row_16 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_21 = 8 + lane / 4;
                        unsigned int dst_17 = RSX_addr + (unsigned int)(r_21 * 64 + (q_1 ^ r_21 >> 1 & 3) * 16);
                        int _min_17 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_21) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_21) : (M - 1));
                        int row_17 = ((1) ? _min_17 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_21);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_17), "l"(SX + (row_17 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_22 = 16 + lane / 4;
                        unsigned int dst_18 = RSX_addr + (unsigned int)(r_22 * 64 + (q_1 ^ r_22 >> 1 & 3) * 16);
                        int _min_18 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_22) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_22) : (M - 1));
                        int row_18 = ((1) ? _min_18 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_22);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_18), "l"(SX + (row_18 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_23 = 24 + lane / 4;
                        unsigned int dst_19 = RSX_addr + (unsigned int)(r_23 * 64 + (q_1 ^ r_23 >> 1 & 3) * 16);
                        int _min_19 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_23) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_23) : (M - 1));
                        int row_19 = ((1) ? _min_19 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_23);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_19), "l"(SX + (row_19 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_24 = 32 + lane / 4;
                        unsigned int dst_20 = RSX_addr + (unsigned int)(r_24 * 64 + (q_1 ^ r_24 >> 1 & 3) * 16);
                        int _min_20 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_24) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_24) : (M - 1));
                        int row_20 = ((1) ? _min_20 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_24);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_20), "l"(SX + (row_20 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_25 = 40 + lane / 4;
                        unsigned int dst_21 = RSX_addr + (unsigned int)(r_25 * 64 + (q_1 ^ r_25 >> 1 & 3) * 16);
                        int _min_21 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_25) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_25) : (M - 1));
                        int row_21 = ((1) ? _min_21 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_25);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_21), "l"(SX + (row_21 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_26 = 48 + lane / 4;
                        unsigned int dst_22 = RSX_addr + (unsigned int)(r_26 * 64 + (q_1 ^ r_26 >> 1 & 3) * 16);
                        int _min_22 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_26) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_26) : (M - 1));
                        int row_22 = ((1) ? _min_22 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_26);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_22), "l"(SX + (row_22 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_27 = 56 + lane / 4;
                        unsigned int dst_23 = RSX_addr + (unsigned int)(r_27 * 64 + (q_1 ^ r_27 >> 1 & 3) * 16);
                        int _min_23 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_27) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_27) : (M - 1));
                        int row_23 = ((1) ? _min_23 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_27);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_23), "l"(SX + (row_23 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_28 = 64 + lane / 4;
                        unsigned int dst_24 = RSX_addr + (unsigned int)(r_28 * 64 + (q_1 ^ r_28 >> 1 & 3) * 16);
                        int _min_24 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_28) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_28) : (M - 1));
                        int row_24 = ((1) ? _min_24 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_28);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_24), "l"(SX + (row_24 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_29 = 72 + lane / 4;
                        unsigned int dst_25 = RSX_addr + (unsigned int)(r_29 * 64 + (q_1 ^ r_29 >> 1 & 3) * 16);
                        int _min_25 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_29) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_29) : (M - 1));
                        int row_25 = ((1) ? _min_25 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_29);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_25), "l"(SX + (row_25 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_30 = 80 + lane / 4;
                        unsigned int dst_26 = RSX_addr + (unsigned int)(r_30 * 64 + (q_1 ^ r_30 >> 1 & 3) * 16);
                        int _min_26 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_30) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_30) : (M - 1));
                        int row_26 = ((1) ? _min_26 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_30);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_26), "l"(SX + (row_26 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_31 = 88 + lane / 4;
                        unsigned int dst_27 = RSX_addr + (unsigned int)(r_31 * 64 + (q_1 ^ r_31 >> 1 & 3) * 16);
                        int _min_27 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_31) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_31) : (M - 1));
                        int row_27 = ((1) ? _min_27 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_31);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_27), "l"(SX + (row_27 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_32 = 96 + lane / 4;
                        unsigned int dst_28 = RSX_addr + (unsigned int)(r_32 * 64 + (q_1 ^ r_32 >> 1 & 3) * 16);
                        int _min_28 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_32) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_32) : (M - 1));
                        int row_28 = ((1) ? _min_28 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_32);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_28), "l"(SX + (row_28 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_33 = 104 + lane / 4;
                        unsigned int dst_29 = RSX_addr + (unsigned int)(r_33 * 64 + (q_1 ^ r_33 >> 1 & 3) * 16);
                        int _min_29 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_33) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_33) : (M - 1));
                        int row_29 = ((1) ? _min_29 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_33);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_29), "l"(SX + (row_29 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_34 = 112 + lane / 4;
                        unsigned int dst_30 = RSX_addr + (unsigned int)(r_34 * 64 + (q_1 ^ r_34 >> 1 & 3) * 16);
                        int _min_30 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_34) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_34) : (M - 1));
                        int row_30 = ((1) ? _min_30 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_34);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_30), "l"(SX + (row_30 * 320 + (kt0 + 4 + q_1) * 16)));
                        int r_35 = 120 + lane / 4;
                        unsigned int dst_31 = RSX_addr + (unsigned int)(r_35 * 64 + (q_1 ^ r_35 >> 1 & 3) * 16);
                        int _min_31 = (((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_35) < (M - 1) ? ((tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_35) : (M - 1));
                        int row_31 = ((1) ? _min_31 : (tile_2 - group_2 * 1088 - f_tile_2 * group_m_tiles_2 + group_2 * 8) * 256 + v * 128 + r_35);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_31), "l"(SX + (row_31 * 320 + (kt0 + 4 + q_1) * 16)));
                        asm volatile("cp.async.commit_group;");
                    } else if (tile_2 + step < tiles) {
                        int group_0 = (tile_2 + step) / 1088;
                        int group_m_tiles_0 = ((8) < (m_tiles - group_0 * 8) ? (8) : (m_tiles - group_0 * 8));
                        int f_tile_0 = (tile_2 + step - group_0 * 1088) / group_m_tiles_0;
                        int q_2 = lane % 4;
                        int r_36 = lane / 4;
                        unsigned int dst_32 = RSX_addr + (unsigned int)(r_36 * 64 + (q_2 ^ r_36 >> 1 & 3) * 16);
                        int _min_32 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_36) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_36) : (M - 1));
                        int row_32 = ((1) ? _min_32 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_36);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_32), "l"(SX + (row_32 * 320 + q_2 * 16)));
                        int r_37 = 8 + lane / 4;
                        unsigned int dst_33 = RSX_addr + (unsigned int)(r_37 * 64 + (q_2 ^ r_37 >> 1 & 3) * 16);
                        int _min_33 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_37) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_37) : (M - 1));
                        int row_33 = ((1) ? _min_33 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_37);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_33), "l"(SX + (row_33 * 320 + q_2 * 16)));
                        int r_38 = 16 + lane / 4;
                        unsigned int dst_34 = RSX_addr + (unsigned int)(r_38 * 64 + (q_2 ^ r_38 >> 1 & 3) * 16);
                        int _min_34 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_38) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_38) : (M - 1));
                        int row_34 = ((1) ? _min_34 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_38);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_34), "l"(SX + (row_34 * 320 + q_2 * 16)));
                        int r_39 = 24 + lane / 4;
                        unsigned int dst_35 = RSX_addr + (unsigned int)(r_39 * 64 + (q_2 ^ r_39 >> 1 & 3) * 16);
                        int _min_35 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_39) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_39) : (M - 1));
                        int row_35 = ((1) ? _min_35 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_39);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_35), "l"(SX + (row_35 * 320 + q_2 * 16)));
                        int r_40 = 32 + lane / 4;
                        unsigned int dst_36 = RSX_addr + (unsigned int)(r_40 * 64 + (q_2 ^ r_40 >> 1 & 3) * 16);
                        int _min_36 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_40) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_40) : (M - 1));
                        int row_36 = ((1) ? _min_36 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_40);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_36), "l"(SX + (row_36 * 320 + q_2 * 16)));
                        int r_41 = 40 + lane / 4;
                        unsigned int dst_37 = RSX_addr + (unsigned int)(r_41 * 64 + (q_2 ^ r_41 >> 1 & 3) * 16);
                        int _min_37 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_41) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_41) : (M - 1));
                        int row_37 = ((1) ? _min_37 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_41);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_37), "l"(SX + (row_37 * 320 + q_2 * 16)));
                        int r_42 = 48 + lane / 4;
                        unsigned int dst_38 = RSX_addr + (unsigned int)(r_42 * 64 + (q_2 ^ r_42 >> 1 & 3) * 16);
                        int _min_38 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_42) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_42) : (M - 1));
                        int row_38 = ((1) ? _min_38 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_42);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_38), "l"(SX + (row_38 * 320 + q_2 * 16)));
                        int r_43 = 56 + lane / 4;
                        unsigned int dst_39 = RSX_addr + (unsigned int)(r_43 * 64 + (q_2 ^ r_43 >> 1 & 3) * 16);
                        int _min_39 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_43) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_43) : (M - 1));
                        int row_39 = ((1) ? _min_39 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_43);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_39), "l"(SX + (row_39 * 320 + q_2 * 16)));
                        int r_44 = 64 + lane / 4;
                        unsigned int dst_40 = RSX_addr + (unsigned int)(r_44 * 64 + (q_2 ^ r_44 >> 1 & 3) * 16);
                        int _min_40 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_44) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_44) : (M - 1));
                        int row_40 = ((1) ? _min_40 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_44);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_40), "l"(SX + (row_40 * 320 + q_2 * 16)));
                        int r_45 = 72 + lane / 4;
                        unsigned int dst_41 = RSX_addr + (unsigned int)(r_45 * 64 + (q_2 ^ r_45 >> 1 & 3) * 16);
                        int _min_41 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_45) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_45) : (M - 1));
                        int row_41 = ((1) ? _min_41 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_45);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_41), "l"(SX + (row_41 * 320 + q_2 * 16)));
                        int r_46 = 80 + lane / 4;
                        unsigned int dst_42 = RSX_addr + (unsigned int)(r_46 * 64 + (q_2 ^ r_46 >> 1 & 3) * 16);
                        int _min_42 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_46) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_46) : (M - 1));
                        int row_42 = ((1) ? _min_42 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_46);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_42), "l"(SX + (row_42 * 320 + q_2 * 16)));
                        int r_47 = 88 + lane / 4;
                        unsigned int dst_43 = RSX_addr + (unsigned int)(r_47 * 64 + (q_2 ^ r_47 >> 1 & 3) * 16);
                        int _min_43 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_47) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_47) : (M - 1));
                        int row_43 = ((1) ? _min_43 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_47);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_43), "l"(SX + (row_43 * 320 + q_2 * 16)));
                        int r_48 = 96 + lane / 4;
                        unsigned int dst_44 = RSX_addr + (unsigned int)(r_48 * 64 + (q_2 ^ r_48 >> 1 & 3) * 16);
                        int _min_44 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_48) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_48) : (M - 1));
                        int row_44 = ((1) ? _min_44 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_48);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_44), "l"(SX + (row_44 * 320 + q_2 * 16)));
                        int r_49 = 104 + lane / 4;
                        unsigned int dst_45 = RSX_addr + (unsigned int)(r_49 * 64 + (q_2 ^ r_49 >> 1 & 3) * 16);
                        int _min_45 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_49) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_49) : (M - 1));
                        int row_45 = ((1) ? _min_45 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_49);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_45), "l"(SX + (row_45 * 320 + q_2 * 16)));
                        int r_50 = 112 + lane / 4;
                        unsigned int dst_46 = RSX_addr + (unsigned int)(r_50 * 64 + (q_2 ^ r_50 >> 1 & 3) * 16);
                        int _min_46 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_50) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_50) : (M - 1));
                        int row_46 = ((1) ? _min_46 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_50);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_46), "l"(SX + (row_46 * 320 + q_2 * 16)));
                        int r_51 = 120 + lane / 4;
                        unsigned int dst_47 = RSX_addr + (unsigned int)(r_51 * 64 + (q_2 ^ r_51 >> 1 & 3) * 16);
                        int _min_47 = (((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_51) < (M - 1) ? ((tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_51) : (M - 1));
                        int row_47 = ((1) ? _min_47 : (tile_2 + step - group_0 * 1088 - f_tile_0 * group_m_tiles_0 + group_0 * 8) * 256 + v * 128 + r_51);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_47), "l"(SX + (row_47 * 320 + q_2 * 16)));
                        asm volatile("cp.async.commit_group;");
                    }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(lane * 16)), "r"(sx_regs[0]), "r"(sx_regs[16]), "r"(sx_regs[32]), "r"(sx_regs[48]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[1]), "r"(sx_regs[17]), "r"(sx_regs[33]), "r"(sx_regs[49]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[2]), "r"(sx_regs[18]), "r"(sx_regs[34]), "r"(sx_regs[50]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[3]), "r"(sx_regs[19]), "r"(sx_regs[35]), "r"(sx_regs[51]) : "memory");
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
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_1 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(lane * 16)), "r"(sx_regs[4]), "r"(sx_regs[20]), "r"(sx_regs[36]), "r"(sx_regs[52]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[5]), "r"(sx_regs[21]), "r"(sx_regs[37]), "r"(sx_regs[53]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[6]), "r"(sx_regs[22]), "r"(sx_regs[38]), "r"(sx_regs[54]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[7]), "r"(sx_regs[23]), "r"(sx_regs[39]), "r"(sx_regs[55]) : "memory");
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
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_1 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(lane * 16)), "r"(sx_regs[8]), "r"(sx_regs[24]), "r"(sx_regs[40]), "r"(sx_regs[56]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[9]), "r"(sx_regs[25]), "r"(sx_regs[41]), "r"(sx_regs[57]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[10]), "r"(sx_regs[26]), "r"(sx_regs[42]), "r"(sx_regs[58]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[11]), "r"(sx_regs[27]), "r"(sx_regs[43]), "r"(sx_regs[59]) : "memory");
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
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_1 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sx_stage) * 8, _phase_empty_1, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(lane * 16)), "r"(sx_regs[12]), "r"(sx_regs[28]), "r"(sx_regs[44]), "r"(sx_regs[60]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(512 + lane * 16)), "r"(sx_regs[13]), "r"(sx_regs[29]), "r"(sx_regs[45]), "r"(sx_regs[61]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1024 + lane * 16)), "r"(sx_regs[14]), "r"(sx_regs[30]), "r"(sx_regs[46]), "r"(sx_regs[62]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SX_addr + sx_stage * 2048 + (unsigned int)(1536 + lane * 16)), "r"(sx_regs[15]), "r"(sx_regs[31]), "r"(sx_regs[47]), "r"(sx_regs[63]) : "memory");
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
                    if (sx_stage == 5) { sx_stage = 0; _phase_empty_1 ^= 1; }
                }
            }
            asm volatile("cp.async.wait_group 0;");
        }
    }
    // ---- Role: sw_warp ----
    if (warp == 3) {
        { // sw_warp_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int sw_stage = 0;
            alignas(8) unsigned int sw_regs[128];
            if (first < tiles) {
                int group_3 = first / 1088;
                int group_m_tiles_3 = ((8) < (m_tiles - group_3 * 8) ? (8) : (m_tiles - group_3 * 8));
                int f_tile_3 = (first - group_3 * 1088) / group_m_tiles_3;
                int q_3 = lane % 4;
                int r_52 = lane / 4;
                unsigned int dst_48 = RSW_addr + (unsigned int)(r_52 * 64 + (q_3 ^ r_52 >> 1 & 3) * 16);
                int _min_0_1 = ((slot * 17408 + f_tile_3 * 128 + r_52) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_52) : (0));
                int row_48 = ((0) ? _min_0_1 : slot * 17408 + f_tile_3 * 128 + r_52);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_48), "l"(SW_gate + (row_48 * 320 + q_3 * 16)));
                int r_53 = 8 + lane / 4;
                unsigned int dst_49 = RSW_addr + (unsigned int)(r_53 * 64 + (q_3 ^ r_53 >> 1 & 3) * 16);
                int _min_1_1 = ((slot * 17408 + f_tile_3 * 128 + r_53) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_53) : (0));
                int row_49 = ((0) ? _min_1_1 : slot * 17408 + f_tile_3 * 128 + r_53);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_49), "l"(SW_gate + (row_49 * 320 + q_3 * 16)));
                int r_54 = 16 + lane / 4;
                unsigned int dst_50 = RSW_addr + (unsigned int)(r_54 * 64 + (q_3 ^ r_54 >> 1 & 3) * 16);
                int _min_2_1 = ((slot * 17408 + f_tile_3 * 128 + r_54) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_54) : (0));
                int row_50 = ((0) ? _min_2_1 : slot * 17408 + f_tile_3 * 128 + r_54);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_50), "l"(SW_gate + (row_50 * 320 + q_3 * 16)));
                int r_55 = 24 + lane / 4;
                unsigned int dst_51 = RSW_addr + (unsigned int)(r_55 * 64 + (q_3 ^ r_55 >> 1 & 3) * 16);
                int _min_3_1 = ((slot * 17408 + f_tile_3 * 128 + r_55) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_55) : (0));
                int row_51 = ((0) ? _min_3_1 : slot * 17408 + f_tile_3 * 128 + r_55);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_51), "l"(SW_gate + (row_51 * 320 + q_3 * 16)));
                int r_56 = 32 + lane / 4;
                unsigned int dst_52 = RSW_addr + (unsigned int)(r_56 * 64 + (q_3 ^ r_56 >> 1 & 3) * 16);
                int _min_4_1 = ((slot * 17408 + f_tile_3 * 128 + r_56) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_56) : (0));
                int row_52 = ((0) ? _min_4_1 : slot * 17408 + f_tile_3 * 128 + r_56);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_52), "l"(SW_gate + (row_52 * 320 + q_3 * 16)));
                int r_57 = 40 + lane / 4;
                unsigned int dst_53 = RSW_addr + (unsigned int)(r_57 * 64 + (q_3 ^ r_57 >> 1 & 3) * 16);
                int _min_5_1 = ((slot * 17408 + f_tile_3 * 128 + r_57) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_57) : (0));
                int row_53 = ((0) ? _min_5_1 : slot * 17408 + f_tile_3 * 128 + r_57);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_53), "l"(SW_gate + (row_53 * 320 + q_3 * 16)));
                int r_58 = 48 + lane / 4;
                unsigned int dst_54 = RSW_addr + (unsigned int)(r_58 * 64 + (q_3 ^ r_58 >> 1 & 3) * 16);
                int _min_6_1 = ((slot * 17408 + f_tile_3 * 128 + r_58) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_58) : (0));
                int row_54 = ((0) ? _min_6_1 : slot * 17408 + f_tile_3 * 128 + r_58);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_54), "l"(SW_gate + (row_54 * 320 + q_3 * 16)));
                int r_59 = 56 + lane / 4;
                unsigned int dst_55 = RSW_addr + (unsigned int)(r_59 * 64 + (q_3 ^ r_59 >> 1 & 3) * 16);
                int _min_7_1 = ((slot * 17408 + f_tile_3 * 128 + r_59) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_59) : (0));
                int row_55 = ((0) ? _min_7_1 : slot * 17408 + f_tile_3 * 128 + r_59);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_55), "l"(SW_gate + (row_55 * 320 + q_3 * 16)));
                int r_60 = 64 + lane / 4;
                unsigned int dst_56 = RSW_addr + (unsigned int)(r_60 * 64 + (q_3 ^ r_60 >> 1 & 3) * 16);
                int _min_8_1 = ((slot * 17408 + f_tile_3 * 128 + r_60) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_60) : (0));
                int row_56 = ((0) ? _min_8_1 : slot * 17408 + f_tile_3 * 128 + r_60);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_56), "l"(SW_gate + (row_56 * 320 + q_3 * 16)));
                int r_61 = 72 + lane / 4;
                unsigned int dst_57 = RSW_addr + (unsigned int)(r_61 * 64 + (q_3 ^ r_61 >> 1 & 3) * 16);
                int _min_9_1 = ((slot * 17408 + f_tile_3 * 128 + r_61) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_61) : (0));
                int row_57 = ((0) ? _min_9_1 : slot * 17408 + f_tile_3 * 128 + r_61);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_57), "l"(SW_gate + (row_57 * 320 + q_3 * 16)));
                int r_62 = 80 + lane / 4;
                unsigned int dst_58 = RSW_addr + (unsigned int)(r_62 * 64 + (q_3 ^ r_62 >> 1 & 3) * 16);
                int _min_10_1 = ((slot * 17408 + f_tile_3 * 128 + r_62) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_62) : (0));
                int row_58 = ((0) ? _min_10_1 : slot * 17408 + f_tile_3 * 128 + r_62);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_58), "l"(SW_gate + (row_58 * 320 + q_3 * 16)));
                int r_63 = 88 + lane / 4;
                unsigned int dst_59 = RSW_addr + (unsigned int)(r_63 * 64 + (q_3 ^ r_63 >> 1 & 3) * 16);
                int _min_11_1 = ((slot * 17408 + f_tile_3 * 128 + r_63) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_63) : (0));
                int row_59 = ((0) ? _min_11_1 : slot * 17408 + f_tile_3 * 128 + r_63);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_59), "l"(SW_gate + (row_59 * 320 + q_3 * 16)));
                int r_64 = 96 + lane / 4;
                unsigned int dst_60 = RSW_addr + (unsigned int)(r_64 * 64 + (q_3 ^ r_64 >> 1 & 3) * 16);
                int _min_12_1 = ((slot * 17408 + f_tile_3 * 128 + r_64) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_64) : (0));
                int row_60 = ((0) ? _min_12_1 : slot * 17408 + f_tile_3 * 128 + r_64);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_60), "l"(SW_gate + (row_60 * 320 + q_3 * 16)));
                int r_65 = 104 + lane / 4;
                unsigned int dst_61 = RSW_addr + (unsigned int)(r_65 * 64 + (q_3 ^ r_65 >> 1 & 3) * 16);
                int _min_13_1 = ((slot * 17408 + f_tile_3 * 128 + r_65) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_65) : (0));
                int row_61 = ((0) ? _min_13_1 : slot * 17408 + f_tile_3 * 128 + r_65);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_61), "l"(SW_gate + (row_61 * 320 + q_3 * 16)));
                int r_66 = 112 + lane / 4;
                unsigned int dst_62 = RSW_addr + (unsigned int)(r_66 * 64 + (q_3 ^ r_66 >> 1 & 3) * 16);
                int _min_14_1 = ((slot * 17408 + f_tile_3 * 128 + r_66) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_66) : (0));
                int row_62 = ((0) ? _min_14_1 : slot * 17408 + f_tile_3 * 128 + r_66);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_62), "l"(SW_gate + (row_62 * 320 + q_3 * 16)));
                int r_67 = 120 + lane / 4;
                unsigned int dst_63 = RSW_addr + (unsigned int)(r_67 * 64 + (q_3 ^ r_67 >> 1 & 3) * 16);
                int _min_15_1 = ((slot * 17408 + f_tile_3 * 128 + r_67) < (0) ? (slot * 17408 + f_tile_3 * 128 + r_67) : (0));
                int row_63 = ((0) ? _min_15_1 : slot * 17408 + f_tile_3 * 128 + r_67);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_63), "l"(SW_gate + (row_63 * 320 + q_3 * 16)));
                int r_68 = 128 + lane / 4;
                unsigned int dst_64 = RSW_addr + (unsigned int)(r_68 * 64 + (q_3 ^ r_68 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_64), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_68 - 128) * 320 + q_3 * 16)));
                int r_69 = 136 + lane / 4;
                unsigned int dst_65 = RSW_addr + (unsigned int)(r_69 * 64 + (q_3 ^ r_69 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_65), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_69 - 128) * 320 + q_3 * 16)));
                int r_70 = 144 + lane / 4;
                unsigned int dst_66 = RSW_addr + (unsigned int)(r_70 * 64 + (q_3 ^ r_70 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_66), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_70 - 128) * 320 + q_3 * 16)));
                int r_71 = 152 + lane / 4;
                unsigned int dst_67 = RSW_addr + (unsigned int)(r_71 * 64 + (q_3 ^ r_71 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_67), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_71 - 128) * 320 + q_3 * 16)));
                int r_72 = 160 + lane / 4;
                unsigned int dst_68 = RSW_addr + (unsigned int)(r_72 * 64 + (q_3 ^ r_72 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_68), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_72 - 128) * 320 + q_3 * 16)));
                int r_73 = 168 + lane / 4;
                unsigned int dst_69 = RSW_addr + (unsigned int)(r_73 * 64 + (q_3 ^ r_73 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_69), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_73 - 128) * 320 + q_3 * 16)));
                int r_74 = 176 + lane / 4;
                unsigned int dst_70 = RSW_addr + (unsigned int)(r_74 * 64 + (q_3 ^ r_74 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_70), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_74 - 128) * 320 + q_3 * 16)));
                int r_75 = 184 + lane / 4;
                unsigned int dst_71 = RSW_addr + (unsigned int)(r_75 * 64 + (q_3 ^ r_75 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_71), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_75 - 128) * 320 + q_3 * 16)));
                int r_76 = 192 + lane / 4;
                unsigned int dst_72 = RSW_addr + (unsigned int)(r_76 * 64 + (q_3 ^ r_76 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_72), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_76 - 128) * 320 + q_3 * 16)));
                int r_77 = 200 + lane / 4;
                unsigned int dst_73 = RSW_addr + (unsigned int)(r_77 * 64 + (q_3 ^ r_77 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_73), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_77 - 128) * 320 + q_3 * 16)));
                int r_78 = 208 + lane / 4;
                unsigned int dst_74 = RSW_addr + (unsigned int)(r_78 * 64 + (q_3 ^ r_78 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_74), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_78 - 128) * 320 + q_3 * 16)));
                int r_79 = 216 + lane / 4;
                unsigned int dst_75 = RSW_addr + (unsigned int)(r_79 * 64 + (q_3 ^ r_79 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_75), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_79 - 128) * 320 + q_3 * 16)));
                int r_80 = 224 + lane / 4;
                unsigned int dst_76 = RSW_addr + (unsigned int)(r_80 * 64 + (q_3 ^ r_80 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_76), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_80 - 128) * 320 + q_3 * 16)));
                int r_81 = 232 + lane / 4;
                unsigned int dst_77 = RSW_addr + (unsigned int)(r_81 * 64 + (q_3 ^ r_81 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_77), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_81 - 128) * 320 + q_3 * 16)));
                int r_82 = 240 + lane / 4;
                unsigned int dst_78 = RSW_addr + (unsigned int)(r_82 * 64 + (q_3 ^ r_82 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_78), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_82 - 128) * 320 + q_3 * 16)));
                int r_83 = 248 + lane / 4;
                unsigned int dst_79 = RSW_addr + (unsigned int)(r_83 * 64 + (q_3 ^ r_83 >> 1 & 3) * 16);
                asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                    :: "r"(dst_79), "l"(SW_up + ((slot * 17408 + f_tile_3 * 128 + r_83 - 128) * 320 + q_3 * 16)));
                asm volatile("cp.async.commit_group;");
            }
            unsigned int _phase_empty_2 = 1;
            #pragma unroll 1
            for (int tile_3 = first; tile_3 < tiles; tile_3 += step) {
                int group_4 = tile_3 / 1088;
                int group_m_tiles_4 = ((8) < (m_tiles - group_4 * 8) ? (8) : (m_tiles - group_4 * 8));
                int f_tile_4 = (tile_3 - group_4 * 1088) / group_m_tiles_4;
                #pragma unroll 1
                for (int kt0_1 = 0; kt0_1 < 20; kt0_1 += 4) {
                    asm volatile("cp.async.wait_group 0;");
                    __syncwarp();
                    int r_84 = lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[0])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(0) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[4])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(4) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[8])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(8) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[12])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(12) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_84 * 64 + (r_84 >> 1 & 3 ^ 3) * 16)));
                    int r_85 = 32 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[16])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(16) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(16) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(16) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[20])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(20) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(20) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(20) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[24])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(24) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(24) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(24) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[28])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(28) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(28) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(28) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_85 * 64 + (r_85 >> 1 & 3 ^ 3) * 16)));
                    int r_86 = 64 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[32])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(32) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(32) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(32) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[36])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(36) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(36) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(36) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[40])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(40) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(40) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(40) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[44])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(44) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(44) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(44) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_86 * 64 + (r_86 >> 1 & 3 ^ 3) * 16)));
                    int r_87 = 96 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[48])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(48) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(48) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(48) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[52])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(52) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(52) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(52) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[56])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(56) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(56) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(56) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[60])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(60) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(60) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(60) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_87 * 64 + (r_87 >> 1 & 3 ^ 3) * 16)));
                    int r_88 = 128 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[64])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(64) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(64) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(64) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[68])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(68) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(68) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(68) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[72])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(72) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(72) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(72) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[76])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(76) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(76) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(76) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_88 * 64 + (r_88 >> 1 & 3 ^ 3) * 16)));
                    int r_89 = 160 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[80])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(80) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(80) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(80) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[84])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(84) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(84) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(84) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[88])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(88) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(88) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(88) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[92])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(92) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(92) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(92) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_89 * 64 + (r_89 >> 1 & 3 ^ 3) * 16)));
                    int r_90 = 192 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[96])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(96) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(96) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(96) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[100])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(100) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(100) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(100) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[104])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(104) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(104) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(104) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[108])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(108) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(108) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(108) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_90 * 64 + (r_90 >> 1 & 3 ^ 3) * 16)));
                    int r_91 = 224 + lane;
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[112])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(112) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(112) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(112) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 0) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[116])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(116) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(116) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(116) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 1) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[120])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(120) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(120) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(120) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 2) * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[124])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(124) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(124) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&sw_regs[(124) + 3]))
                        : "r"(RSW_addr + (unsigned int)(r_91 * 64 + (r_91 >> 1 & 3 ^ 3) * 16)));
                    __syncwarp();
                    if (kt0_1 + 4 < 20) {
                        int q_4 = lane % 4;
                        int r_92 = lane / 4;
                        unsigned int dst_80 = RSW_addr + (unsigned int)(r_92 * 64 + (q_4 ^ r_92 >> 1 & 3) * 16);
                        int _min_16_1 = ((slot * 17408 + f_tile_4 * 128 + r_92) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_92) : (0));
                        int row_64 = ((0) ? _min_16_1 : slot * 17408 + f_tile_4 * 128 + r_92);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_80), "l"(SW_gate + (row_64 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_93 = 8 + lane / 4;
                        unsigned int dst_81 = RSW_addr + (unsigned int)(r_93 * 64 + (q_4 ^ r_93 >> 1 & 3) * 16);
                        int _min_17_1 = ((slot * 17408 + f_tile_4 * 128 + r_93) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_93) : (0));
                        int row_65 = ((0) ? _min_17_1 : slot * 17408 + f_tile_4 * 128 + r_93);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_81), "l"(SW_gate + (row_65 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_94 = 16 + lane / 4;
                        unsigned int dst_82 = RSW_addr + (unsigned int)(r_94 * 64 + (q_4 ^ r_94 >> 1 & 3) * 16);
                        int _min_18_1 = ((slot * 17408 + f_tile_4 * 128 + r_94) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_94) : (0));
                        int row_66 = ((0) ? _min_18_1 : slot * 17408 + f_tile_4 * 128 + r_94);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_82), "l"(SW_gate + (row_66 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_95 = 24 + lane / 4;
                        unsigned int dst_83 = RSW_addr + (unsigned int)(r_95 * 64 + (q_4 ^ r_95 >> 1 & 3) * 16);
                        int _min_19_1 = ((slot * 17408 + f_tile_4 * 128 + r_95) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_95) : (0));
                        int row_67 = ((0) ? _min_19_1 : slot * 17408 + f_tile_4 * 128 + r_95);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_83), "l"(SW_gate + (row_67 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_96 = 32 + lane / 4;
                        unsigned int dst_84 = RSW_addr + (unsigned int)(r_96 * 64 + (q_4 ^ r_96 >> 1 & 3) * 16);
                        int _min_20_1 = ((slot * 17408 + f_tile_4 * 128 + r_96) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_96) : (0));
                        int row_68 = ((0) ? _min_20_1 : slot * 17408 + f_tile_4 * 128 + r_96);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_84), "l"(SW_gate + (row_68 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_97 = 40 + lane / 4;
                        unsigned int dst_85 = RSW_addr + (unsigned int)(r_97 * 64 + (q_4 ^ r_97 >> 1 & 3) * 16);
                        int _min_21_1 = ((slot * 17408 + f_tile_4 * 128 + r_97) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_97) : (0));
                        int row_69 = ((0) ? _min_21_1 : slot * 17408 + f_tile_4 * 128 + r_97);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_85), "l"(SW_gate + (row_69 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_98 = 48 + lane / 4;
                        unsigned int dst_86 = RSW_addr + (unsigned int)(r_98 * 64 + (q_4 ^ r_98 >> 1 & 3) * 16);
                        int _min_22_1 = ((slot * 17408 + f_tile_4 * 128 + r_98) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_98) : (0));
                        int row_70 = ((0) ? _min_22_1 : slot * 17408 + f_tile_4 * 128 + r_98);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_86), "l"(SW_gate + (row_70 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_99 = 56 + lane / 4;
                        unsigned int dst_87 = RSW_addr + (unsigned int)(r_99 * 64 + (q_4 ^ r_99 >> 1 & 3) * 16);
                        int _min_23_1 = ((slot * 17408 + f_tile_4 * 128 + r_99) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_99) : (0));
                        int row_71 = ((0) ? _min_23_1 : slot * 17408 + f_tile_4 * 128 + r_99);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_87), "l"(SW_gate + (row_71 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_100 = 64 + lane / 4;
                        unsigned int dst_88 = RSW_addr + (unsigned int)(r_100 * 64 + (q_4 ^ r_100 >> 1 & 3) * 16);
                        int _min_24_1 = ((slot * 17408 + f_tile_4 * 128 + r_100) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_100) : (0));
                        int row_72 = ((0) ? _min_24_1 : slot * 17408 + f_tile_4 * 128 + r_100);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_88), "l"(SW_gate + (row_72 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_101 = 72 + lane / 4;
                        unsigned int dst_89 = RSW_addr + (unsigned int)(r_101 * 64 + (q_4 ^ r_101 >> 1 & 3) * 16);
                        int _min_25_1 = ((slot * 17408 + f_tile_4 * 128 + r_101) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_101) : (0));
                        int row_73 = ((0) ? _min_25_1 : slot * 17408 + f_tile_4 * 128 + r_101);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_89), "l"(SW_gate + (row_73 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_102 = 80 + lane / 4;
                        unsigned int dst_90 = RSW_addr + (unsigned int)(r_102 * 64 + (q_4 ^ r_102 >> 1 & 3) * 16);
                        int _min_26_1 = ((slot * 17408 + f_tile_4 * 128 + r_102) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_102) : (0));
                        int row_74 = ((0) ? _min_26_1 : slot * 17408 + f_tile_4 * 128 + r_102);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_90), "l"(SW_gate + (row_74 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_103 = 88 + lane / 4;
                        unsigned int dst_91 = RSW_addr + (unsigned int)(r_103 * 64 + (q_4 ^ r_103 >> 1 & 3) * 16);
                        int _min_27_1 = ((slot * 17408 + f_tile_4 * 128 + r_103) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_103) : (0));
                        int row_75 = ((0) ? _min_27_1 : slot * 17408 + f_tile_4 * 128 + r_103);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_91), "l"(SW_gate + (row_75 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_104 = 96 + lane / 4;
                        unsigned int dst_92 = RSW_addr + (unsigned int)(r_104 * 64 + (q_4 ^ r_104 >> 1 & 3) * 16);
                        int _min_28_1 = ((slot * 17408 + f_tile_4 * 128 + r_104) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_104) : (0));
                        int row_76 = ((0) ? _min_28_1 : slot * 17408 + f_tile_4 * 128 + r_104);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_92), "l"(SW_gate + (row_76 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_105 = 104 + lane / 4;
                        unsigned int dst_93 = RSW_addr + (unsigned int)(r_105 * 64 + (q_4 ^ r_105 >> 1 & 3) * 16);
                        int _min_29_1 = ((slot * 17408 + f_tile_4 * 128 + r_105) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_105) : (0));
                        int row_77 = ((0) ? _min_29_1 : slot * 17408 + f_tile_4 * 128 + r_105);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_93), "l"(SW_gate + (row_77 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_106 = 112 + lane / 4;
                        unsigned int dst_94 = RSW_addr + (unsigned int)(r_106 * 64 + (q_4 ^ r_106 >> 1 & 3) * 16);
                        int _min_30_1 = ((slot * 17408 + f_tile_4 * 128 + r_106) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_106) : (0));
                        int row_78 = ((0) ? _min_30_1 : slot * 17408 + f_tile_4 * 128 + r_106);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_94), "l"(SW_gate + (row_78 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_107 = 120 + lane / 4;
                        unsigned int dst_95 = RSW_addr + (unsigned int)(r_107 * 64 + (q_4 ^ r_107 >> 1 & 3) * 16);
                        int _min_31_1 = ((slot * 17408 + f_tile_4 * 128 + r_107) < (0) ? (slot * 17408 + f_tile_4 * 128 + r_107) : (0));
                        int row_79 = ((0) ? _min_31_1 : slot * 17408 + f_tile_4 * 128 + r_107);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_95), "l"(SW_gate + (row_79 * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_108 = 128 + lane / 4;
                        unsigned int dst_96 = RSW_addr + (unsigned int)(r_108 * 64 + (q_4 ^ r_108 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_96), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_108 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_109 = 136 + lane / 4;
                        unsigned int dst_97 = RSW_addr + (unsigned int)(r_109 * 64 + (q_4 ^ r_109 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_97), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_109 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_110 = 144 + lane / 4;
                        unsigned int dst_98 = RSW_addr + (unsigned int)(r_110 * 64 + (q_4 ^ r_110 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_98), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_110 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_111 = 152 + lane / 4;
                        unsigned int dst_99 = RSW_addr + (unsigned int)(r_111 * 64 + (q_4 ^ r_111 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_99), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_111 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_112 = 160 + lane / 4;
                        unsigned int dst_100 = RSW_addr + (unsigned int)(r_112 * 64 + (q_4 ^ r_112 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_100), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_112 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_113 = 168 + lane / 4;
                        unsigned int dst_101 = RSW_addr + (unsigned int)(r_113 * 64 + (q_4 ^ r_113 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_101), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_113 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_114 = 176 + lane / 4;
                        unsigned int dst_102 = RSW_addr + (unsigned int)(r_114 * 64 + (q_4 ^ r_114 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_102), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_114 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_115 = 184 + lane / 4;
                        unsigned int dst_103 = RSW_addr + (unsigned int)(r_115 * 64 + (q_4 ^ r_115 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_103), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_115 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_116 = 192 + lane / 4;
                        unsigned int dst_104 = RSW_addr + (unsigned int)(r_116 * 64 + (q_4 ^ r_116 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_104), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_116 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_117 = 200 + lane / 4;
                        unsigned int dst_105 = RSW_addr + (unsigned int)(r_117 * 64 + (q_4 ^ r_117 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_105), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_117 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_118 = 208 + lane / 4;
                        unsigned int dst_106 = RSW_addr + (unsigned int)(r_118 * 64 + (q_4 ^ r_118 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_106), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_118 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_119 = 216 + lane / 4;
                        unsigned int dst_107 = RSW_addr + (unsigned int)(r_119 * 64 + (q_4 ^ r_119 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_107), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_119 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_120 = 224 + lane / 4;
                        unsigned int dst_108 = RSW_addr + (unsigned int)(r_120 * 64 + (q_4 ^ r_120 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_108), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_120 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_121 = 232 + lane / 4;
                        unsigned int dst_109 = RSW_addr + (unsigned int)(r_121 * 64 + (q_4 ^ r_121 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_109), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_121 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_122 = 240 + lane / 4;
                        unsigned int dst_110 = RSW_addr + (unsigned int)(r_122 * 64 + (q_4 ^ r_122 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_110), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_122 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        int r_123 = 248 + lane / 4;
                        unsigned int dst_111 = RSW_addr + (unsigned int)(r_123 * 64 + (q_4 ^ r_123 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_111), "l"(SW_up + ((slot * 17408 + f_tile_4 * 128 + r_123 - 128) * 320 + (kt0_1 + 4 + q_4) * 16)));
                        asm volatile("cp.async.commit_group;");
                    } else if (tile_3 + step < tiles) {
                        int group_1_1 = (tile_3 + step) / 1088;
                        int group_m_tiles_1_1 = ((8) < (m_tiles - group_1_1 * 8) ? (8) : (m_tiles - group_1_1 * 8));
                        int f_tile_1_1 = (tile_3 + step - group_1_1 * 1088) / group_m_tiles_1_1;
                        int q_5 = lane % 4;
                        int r_124 = lane / 4;
                        unsigned int dst_112 = RSW_addr + (unsigned int)(r_124 * 64 + (q_5 ^ r_124 >> 1 & 3) * 16);
                        int _min_32_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_124) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_124) : (0));
                        int row_80 = ((0) ? _min_32_1 : slot * 17408 + f_tile_1_1 * 128 + r_124);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_112), "l"(SW_gate + (row_80 * 320 + q_5 * 16)));
                        int r_125 = 8 + lane / 4;
                        unsigned int dst_113 = RSW_addr + (unsigned int)(r_125 * 64 + (q_5 ^ r_125 >> 1 & 3) * 16);
                        int _min_33_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_125) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_125) : (0));
                        int row_81 = ((0) ? _min_33_1 : slot * 17408 + f_tile_1_1 * 128 + r_125);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_113), "l"(SW_gate + (row_81 * 320 + q_5 * 16)));
                        int r_126 = 16 + lane / 4;
                        unsigned int dst_114 = RSW_addr + (unsigned int)(r_126 * 64 + (q_5 ^ r_126 >> 1 & 3) * 16);
                        int _min_34_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_126) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_126) : (0));
                        int row_82 = ((0) ? _min_34_1 : slot * 17408 + f_tile_1_1 * 128 + r_126);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_114), "l"(SW_gate + (row_82 * 320 + q_5 * 16)));
                        int r_127 = 24 + lane / 4;
                        unsigned int dst_115 = RSW_addr + (unsigned int)(r_127 * 64 + (q_5 ^ r_127 >> 1 & 3) * 16);
                        int _min_35_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_127) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_127) : (0));
                        int row_83 = ((0) ? _min_35_1 : slot * 17408 + f_tile_1_1 * 128 + r_127);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_115), "l"(SW_gate + (row_83 * 320 + q_5 * 16)));
                        int r_128 = 32 + lane / 4;
                        unsigned int dst_116 = RSW_addr + (unsigned int)(r_128 * 64 + (q_5 ^ r_128 >> 1 & 3) * 16);
                        int _min_36_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_128) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_128) : (0));
                        int row_84 = ((0) ? _min_36_1 : slot * 17408 + f_tile_1_1 * 128 + r_128);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_116), "l"(SW_gate + (row_84 * 320 + q_5 * 16)));
                        int r_129 = 40 + lane / 4;
                        unsigned int dst_117 = RSW_addr + (unsigned int)(r_129 * 64 + (q_5 ^ r_129 >> 1 & 3) * 16);
                        int _min_37_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_129) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_129) : (0));
                        int row_85 = ((0) ? _min_37_1 : slot * 17408 + f_tile_1_1 * 128 + r_129);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_117), "l"(SW_gate + (row_85 * 320 + q_5 * 16)));
                        int r_130 = 48 + lane / 4;
                        unsigned int dst_118 = RSW_addr + (unsigned int)(r_130 * 64 + (q_5 ^ r_130 >> 1 & 3) * 16);
                        int _min_38_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_130) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_130) : (0));
                        int row_86 = ((0) ? _min_38_1 : slot * 17408 + f_tile_1_1 * 128 + r_130);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_118), "l"(SW_gate + (row_86 * 320 + q_5 * 16)));
                        int r_131 = 56 + lane / 4;
                        unsigned int dst_119 = RSW_addr + (unsigned int)(r_131 * 64 + (q_5 ^ r_131 >> 1 & 3) * 16);
                        int _min_39_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_131) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_131) : (0));
                        int row_87 = ((0) ? _min_39_1 : slot * 17408 + f_tile_1_1 * 128 + r_131);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_119), "l"(SW_gate + (row_87 * 320 + q_5 * 16)));
                        int r_132 = 64 + lane / 4;
                        unsigned int dst_120 = RSW_addr + (unsigned int)(r_132 * 64 + (q_5 ^ r_132 >> 1 & 3) * 16);
                        int _min_40_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_132) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_132) : (0));
                        int row_88 = ((0) ? _min_40_1 : slot * 17408 + f_tile_1_1 * 128 + r_132);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_120), "l"(SW_gate + (row_88 * 320 + q_5 * 16)));
                        int r_133 = 72 + lane / 4;
                        unsigned int dst_121 = RSW_addr + (unsigned int)(r_133 * 64 + (q_5 ^ r_133 >> 1 & 3) * 16);
                        int _min_41_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_133) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_133) : (0));
                        int row_89 = ((0) ? _min_41_1 : slot * 17408 + f_tile_1_1 * 128 + r_133);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_121), "l"(SW_gate + (row_89 * 320 + q_5 * 16)));
                        int r_134 = 80 + lane / 4;
                        unsigned int dst_122 = RSW_addr + (unsigned int)(r_134 * 64 + (q_5 ^ r_134 >> 1 & 3) * 16);
                        int _min_42_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_134) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_134) : (0));
                        int row_90 = ((0) ? _min_42_1 : slot * 17408 + f_tile_1_1 * 128 + r_134);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_122), "l"(SW_gate + (row_90 * 320 + q_5 * 16)));
                        int r_135 = 88 + lane / 4;
                        unsigned int dst_123 = RSW_addr + (unsigned int)(r_135 * 64 + (q_5 ^ r_135 >> 1 & 3) * 16);
                        int _min_43_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_135) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_135) : (0));
                        int row_91 = ((0) ? _min_43_1 : slot * 17408 + f_tile_1_1 * 128 + r_135);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_123), "l"(SW_gate + (row_91 * 320 + q_5 * 16)));
                        int r_136 = 96 + lane / 4;
                        unsigned int dst_124 = RSW_addr + (unsigned int)(r_136 * 64 + (q_5 ^ r_136 >> 1 & 3) * 16);
                        int _min_44_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_136) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_136) : (0));
                        int row_92 = ((0) ? _min_44_1 : slot * 17408 + f_tile_1_1 * 128 + r_136);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_124), "l"(SW_gate + (row_92 * 320 + q_5 * 16)));
                        int r_137 = 104 + lane / 4;
                        unsigned int dst_125 = RSW_addr + (unsigned int)(r_137 * 64 + (q_5 ^ r_137 >> 1 & 3) * 16);
                        int _min_45_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_137) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_137) : (0));
                        int row_93 = ((0) ? _min_45_1 : slot * 17408 + f_tile_1_1 * 128 + r_137);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_125), "l"(SW_gate + (row_93 * 320 + q_5 * 16)));
                        int r_138 = 112 + lane / 4;
                        unsigned int dst_126 = RSW_addr + (unsigned int)(r_138 * 64 + (q_5 ^ r_138 >> 1 & 3) * 16);
                        int _min_46_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_138) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_138) : (0));
                        int row_94 = ((0) ? _min_46_1 : slot * 17408 + f_tile_1_1 * 128 + r_138);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_126), "l"(SW_gate + (row_94 * 320 + q_5 * 16)));
                        int r_139 = 120 + lane / 4;
                        unsigned int dst_127 = RSW_addr + (unsigned int)(r_139 * 64 + (q_5 ^ r_139 >> 1 & 3) * 16);
                        int _min_47_1 = ((slot * 17408 + f_tile_1_1 * 128 + r_139) < (0) ? (slot * 17408 + f_tile_1_1 * 128 + r_139) : (0));
                        int row_95 = ((0) ? _min_47_1 : slot * 17408 + f_tile_1_1 * 128 + r_139);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_127), "l"(SW_gate + (row_95 * 320 + q_5 * 16)));
                        int r_140 = 128 + lane / 4;
                        unsigned int dst_128 = RSW_addr + (unsigned int)(r_140 * 64 + (q_5 ^ r_140 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_128), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_140 - 128) * 320 + q_5 * 16)));
                        int r_141 = 136 + lane / 4;
                        unsigned int dst_129 = RSW_addr + (unsigned int)(r_141 * 64 + (q_5 ^ r_141 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_129), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_141 - 128) * 320 + q_5 * 16)));
                        int r_142 = 144 + lane / 4;
                        unsigned int dst_130 = RSW_addr + (unsigned int)(r_142 * 64 + (q_5 ^ r_142 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_130), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_142 - 128) * 320 + q_5 * 16)));
                        int r_143 = 152 + lane / 4;
                        unsigned int dst_131 = RSW_addr + (unsigned int)(r_143 * 64 + (q_5 ^ r_143 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_131), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_143 - 128) * 320 + q_5 * 16)));
                        int r_144 = 160 + lane / 4;
                        unsigned int dst_132 = RSW_addr + (unsigned int)(r_144 * 64 + (q_5 ^ r_144 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_132), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_144 - 128) * 320 + q_5 * 16)));
                        int r_145 = 168 + lane / 4;
                        unsigned int dst_133 = RSW_addr + (unsigned int)(r_145 * 64 + (q_5 ^ r_145 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_133), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_145 - 128) * 320 + q_5 * 16)));
                        int r_146 = 176 + lane / 4;
                        unsigned int dst_134 = RSW_addr + (unsigned int)(r_146 * 64 + (q_5 ^ r_146 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_134), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_146 - 128) * 320 + q_5 * 16)));
                        int r_147 = 184 + lane / 4;
                        unsigned int dst_135 = RSW_addr + (unsigned int)(r_147 * 64 + (q_5 ^ r_147 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_135), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_147 - 128) * 320 + q_5 * 16)));
                        int r_148 = 192 + lane / 4;
                        unsigned int dst_136 = RSW_addr + (unsigned int)(r_148 * 64 + (q_5 ^ r_148 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_136), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_148 - 128) * 320 + q_5 * 16)));
                        int r_149 = 200 + lane / 4;
                        unsigned int dst_137 = RSW_addr + (unsigned int)(r_149 * 64 + (q_5 ^ r_149 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_137), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_149 - 128) * 320 + q_5 * 16)));
                        int r_150 = 208 + lane / 4;
                        unsigned int dst_138 = RSW_addr + (unsigned int)(r_150 * 64 + (q_5 ^ r_150 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_138), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_150 - 128) * 320 + q_5 * 16)));
                        int r_151 = 216 + lane / 4;
                        unsigned int dst_139 = RSW_addr + (unsigned int)(r_151 * 64 + (q_5 ^ r_151 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_139), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_151 - 128) * 320 + q_5 * 16)));
                        int r_152 = 224 + lane / 4;
                        unsigned int dst_140 = RSW_addr + (unsigned int)(r_152 * 64 + (q_5 ^ r_152 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_140), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_152 - 128) * 320 + q_5 * 16)));
                        int r_153 = 232 + lane / 4;
                        unsigned int dst_141 = RSW_addr + (unsigned int)(r_153 * 64 + (q_5 ^ r_153 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_141), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_153 - 128) * 320 + q_5 * 16)));
                        int r_154 = 240 + lane / 4;
                        unsigned int dst_142 = RSW_addr + (unsigned int)(r_154 * 64 + (q_5 ^ r_154 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_142), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_154 - 128) * 320 + q_5 * 16)));
                        int r_155 = 248 + lane / 4;
                        unsigned int dst_143 = RSW_addr + (unsigned int)(r_155 * 64 + (q_5 ^ r_155 >> 1 & 3) * 16);
                        asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 16;"
                            :: "r"(dst_143), "l"(SW_up + ((slot * 17408 + f_tile_1_1 * 128 + r_155 - 128) * 320 + q_5 * 16)));
                        asm volatile("cp.async.commit_group;");
                    }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(lane * 16)), "r"(sw_regs[0]), "r"(sw_regs[16]), "r"(sw_regs[32]), "r"(sw_regs[48]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[64]), "r"(sw_regs[80]), "r"(sw_regs[96]), "r"(sw_regs[112]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[1]), "r"(sw_regs[17]), "r"(sw_regs[33]), "r"(sw_regs[49]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[65]), "r"(sw_regs[81]), "r"(sw_regs[97]), "r"(sw_regs[113]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sw_regs[2]), "r"(sw_regs[18]), "r"(sw_regs[34]), "r"(sw_regs[50]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sw_regs[66]), "r"(sw_regs[82]), "r"(sw_regs[98]), "r"(sw_regs[114]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sw_regs[3]), "r"(sw_regs[19]), "r"(sw_regs[35]), "r"(sw_regs[51]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sw_regs[67]), "r"(sw_regs[83]), "r"(sw_regs[99]), "r"(sw_regs[115]) : "memory");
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
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_2 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(lane * 16)), "r"(sw_regs[4]), "r"(sw_regs[20]), "r"(sw_regs[36]), "r"(sw_regs[52]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[68]), "r"(sw_regs[84]), "r"(sw_regs[100]), "r"(sw_regs[116]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[5]), "r"(sw_regs[21]), "r"(sw_regs[37]), "r"(sw_regs[53]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[69]), "r"(sw_regs[85]), "r"(sw_regs[101]), "r"(sw_regs[117]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sw_regs[6]), "r"(sw_regs[22]), "r"(sw_regs[38]), "r"(sw_regs[54]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sw_regs[70]), "r"(sw_regs[86]), "r"(sw_regs[102]), "r"(sw_regs[118]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sw_regs[7]), "r"(sw_regs[23]), "r"(sw_regs[39]), "r"(sw_regs[55]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sw_regs[71]), "r"(sw_regs[87]), "r"(sw_regs[103]), "r"(sw_regs[119]) : "memory");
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
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_2 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(lane * 16)), "r"(sw_regs[8]), "r"(sw_regs[24]), "r"(sw_regs[40]), "r"(sw_regs[56]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[72]), "r"(sw_regs[88]), "r"(sw_regs[104]), "r"(sw_regs[120]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[9]), "r"(sw_regs[25]), "r"(sw_regs[41]), "r"(sw_regs[57]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[73]), "r"(sw_regs[89]), "r"(sw_regs[105]), "r"(sw_regs[121]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sw_regs[10]), "r"(sw_regs[26]), "r"(sw_regs[42]), "r"(sw_regs[58]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sw_regs[74]), "r"(sw_regs[90]), "r"(sw_regs[106]), "r"(sw_regs[122]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sw_regs[11]), "r"(sw_regs[27]), "r"(sw_regs[43]), "r"(sw_regs[59]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sw_regs[75]), "r"(sw_regs[91]), "r"(sw_regs[107]), "r"(sw_regs[123]) : "memory");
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
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_2 ^= 1; }
                    mbarrier_wait_cluster_hint(empty_addr + (sw_stage) * 8, _phase_empty_2, 10000000);
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(lane * 16)), "r"(sw_regs[12]), "r"(sw_regs[28]), "r"(sw_regs[44]), "r"(sw_regs[60]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(512 + lane * 16)), "r"(sw_regs[76]), "r"(sw_regs[92]), "r"(sw_regs[108]), "r"(sw_regs[124]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1024 + lane * 16)), "r"(sw_regs[13]), "r"(sw_regs[29]), "r"(sw_regs[45]), "r"(sw_regs[61]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(1536 + lane * 16)), "r"(sw_regs[77]), "r"(sw_regs[93]), "r"(sw_regs[109]), "r"(sw_regs[125]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2048 + lane * 16)), "r"(sw_regs[14]), "r"(sw_regs[30]), "r"(sw_regs[46]), "r"(sw_regs[62]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(2560 + lane * 16)), "r"(sw_regs[78]), "r"(sw_regs[94]), "r"(sw_regs[110]), "r"(sw_regs[126]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3072 + lane * 16)), "r"(sw_regs[15]), "r"(sw_regs[31]), "r"(sw_regs[47]), "r"(sw_regs[63]) : "memory");
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(SW_addr + sw_stage * 4096 + (unsigned int)(3584 + lane * 16)), "r"(sw_regs[79]), "r"(sw_regs[95]), "r"(sw_regs[111]), "r"(sw_regs[127]) : "memory");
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
                    if (sw_stage == 5) { sw_stage = 0; _phase_empty_2 ^= 1; }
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
            float g_scale = layer_gx[layer * 8 + 4] * layer_gw[layer * 8 + 4];
            float u_scale = layer_gx[layer * 8 + 5] * layer_gw[layer * 8 + 5];
            float q_g = layer_gx[layer * 8 + 6];
            float q_den;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_den) : "f"(q_g), "f"(6.0f));
            alignas(8) float accum[32];
            alignas(8) unsigned int gw[64];
            alignas(8) unsigned int uw[64];
            alignas(8) float gv[16];
            alignas(8) float uv[16];
            alignas(8) unsigned int bw[8];
            alignas(8) unsigned int codes[4];
            alignas(8) unsigned int block_codes[2];
            unsigned int _phase_acc_full = 0;
            #pragma unroll 1
            for (int tile_4 = first; tile_4 < tiles; tile_4 += step) {
                int group_5 = tile_4 / 1088;
                int group_m_tiles_5 = ((8) < (m_tiles - group_5 * 8) ? (8) : (m_tiles - group_5 * 8));
                int f_tile_5 = (tile_4 - group_5 * 1088) / group_m_tiles_5;
                int m_tile_1 = tile_4 - group_5 * 1088 - f_tile_5 * group_m_tiles_5 + group_5 * 8;
                int row = m_tile_1 * 256 + v * 128 + epi_warp * 32 + lane;
                int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16);
                mbarrier_wait_cluster_hint(acc_full_addr, _phase_acc_full, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_0;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_0) : "f"(accum[1] * g_scale), "f"(accum[0] * g_scale));
                gw[0] = _cvt_rn_f16x2_f32_0;
                uint32_t _cvt_rn_f16x2_f32_1;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_1) : "f"(accum[3] * g_scale), "f"(accum[2] * g_scale));
                gw[1] = _cvt_rn_f16x2_f32_1;
                uint32_t _cvt_rn_f16x2_f32_2;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_2) : "f"(accum[5] * g_scale), "f"(accum[4] * g_scale));
                gw[2] = _cvt_rn_f16x2_f32_2;
                uint32_t _cvt_rn_f16x2_f32_3;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_3) : "f"(accum[7] * g_scale), "f"(accum[6] * g_scale));
                gw[3] = _cvt_rn_f16x2_f32_3;
                uint32_t _cvt_rn_f16x2_f32_4;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_4) : "f"(accum[9] * g_scale), "f"(accum[8] * g_scale));
                gw[4] = _cvt_rn_f16x2_f32_4;
                uint32_t _cvt_rn_f16x2_f32_5;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_5) : "f"(accum[11] * g_scale), "f"(accum[10] * g_scale));
                gw[5] = _cvt_rn_f16x2_f32_5;
                uint32_t _cvt_rn_f16x2_f32_6;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_6) : "f"(accum[13] * g_scale), "f"(accum[12] * g_scale));
                gw[6] = _cvt_rn_f16x2_f32_6;
                uint32_t _cvt_rn_f16x2_f32_7;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_7) : "f"(accum[15] * g_scale), "f"(accum[14] * g_scale));
                gw[7] = _cvt_rn_f16x2_f32_7;
                uint32_t _cvt_rn_f16x2_f32_8;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_8) : "f"(accum[17] * g_scale), "f"(accum[16] * g_scale));
                gw[8] = _cvt_rn_f16x2_f32_8;
                uint32_t _cvt_rn_f16x2_f32_9;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_9) : "f"(accum[19] * g_scale), "f"(accum[18] * g_scale));
                gw[9] = _cvt_rn_f16x2_f32_9;
                uint32_t _cvt_rn_f16x2_f32_10;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_10) : "f"(accum[21] * g_scale), "f"(accum[20] * g_scale));
                gw[10] = _cvt_rn_f16x2_f32_10;
                uint32_t _cvt_rn_f16x2_f32_11;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_11) : "f"(accum[23] * g_scale), "f"(accum[22] * g_scale));
                gw[11] = _cvt_rn_f16x2_f32_11;
                uint32_t _cvt_rn_f16x2_f32_12;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_12) : "f"(accum[25] * g_scale), "f"(accum[24] * g_scale));
                gw[12] = _cvt_rn_f16x2_f32_12;
                uint32_t _cvt_rn_f16x2_f32_13;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_13) : "f"(accum[27] * g_scale), "f"(accum[26] * g_scale));
                gw[13] = _cvt_rn_f16x2_f32_13;
                uint32_t _cvt_rn_f16x2_f32_14;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_14) : "f"(accum[29] * g_scale), "f"(accum[28] * g_scale));
                gw[14] = _cvt_rn_f16x2_f32_14;
                uint32_t _cvt_rn_f16x2_f32_15;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_15) : "f"(accum[31] * g_scale), "f"(accum[30] * g_scale));
                gw[15] = _cvt_rn_f16x2_f32_15;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 128));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_16;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_16) : "f"(accum[1] * u_scale), "f"(accum[0] * u_scale));
                uw[0] = _cvt_rn_f16x2_f32_16;
                uint32_t _cvt_rn_f16x2_f32_17;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_17) : "f"(accum[3] * u_scale), "f"(accum[2] * u_scale));
                uw[1] = _cvt_rn_f16x2_f32_17;
                uint32_t _cvt_rn_f16x2_f32_18;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_18) : "f"(accum[5] * u_scale), "f"(accum[4] * u_scale));
                uw[2] = _cvt_rn_f16x2_f32_18;
                uint32_t _cvt_rn_f16x2_f32_19;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_19) : "f"(accum[7] * u_scale), "f"(accum[6] * u_scale));
                uw[3] = _cvt_rn_f16x2_f32_19;
                uint32_t _cvt_rn_f16x2_f32_20;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_20) : "f"(accum[9] * u_scale), "f"(accum[8] * u_scale));
                uw[4] = _cvt_rn_f16x2_f32_20;
                uint32_t _cvt_rn_f16x2_f32_21;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_21) : "f"(accum[11] * u_scale), "f"(accum[10] * u_scale));
                uw[5] = _cvt_rn_f16x2_f32_21;
                uint32_t _cvt_rn_f16x2_f32_22;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_22) : "f"(accum[13] * u_scale), "f"(accum[12] * u_scale));
                uw[6] = _cvt_rn_f16x2_f32_22;
                uint32_t _cvt_rn_f16x2_f32_23;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_23) : "f"(accum[15] * u_scale), "f"(accum[14] * u_scale));
                uw[7] = _cvt_rn_f16x2_f32_23;
                uint32_t _cvt_rn_f16x2_f32_24;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_24) : "f"(accum[17] * u_scale), "f"(accum[16] * u_scale));
                uw[8] = _cvt_rn_f16x2_f32_24;
                uint32_t _cvt_rn_f16x2_f32_25;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_25) : "f"(accum[19] * u_scale), "f"(accum[18] * u_scale));
                uw[9] = _cvt_rn_f16x2_f32_25;
                uint32_t _cvt_rn_f16x2_f32_26;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_26) : "f"(accum[21] * u_scale), "f"(accum[20] * u_scale));
                uw[10] = _cvt_rn_f16x2_f32_26;
                uint32_t _cvt_rn_f16x2_f32_27;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_27) : "f"(accum[23] * u_scale), "f"(accum[22] * u_scale));
                uw[11] = _cvt_rn_f16x2_f32_27;
                uint32_t _cvt_rn_f16x2_f32_28;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_28) : "f"(accum[25] * u_scale), "f"(accum[24] * u_scale));
                uw[12] = _cvt_rn_f16x2_f32_28;
                uint32_t _cvt_rn_f16x2_f32_29;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_29) : "f"(accum[27] * u_scale), "f"(accum[26] * u_scale));
                uw[13] = _cvt_rn_f16x2_f32_29;
                uint32_t _cvt_rn_f16x2_f32_30;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_30) : "f"(accum[29] * u_scale), "f"(accum[28] * u_scale));
                uw[14] = _cvt_rn_f16x2_f32_30;
                uint32_t _cvt_rn_f16x2_f32_31;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_31) : "f"(accum[31] * u_scale), "f"(accum[30] * u_scale));
                uw[15] = _cvt_rn_f16x2_f32_31;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_32;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_32) : "f"(accum[1] * g_scale), "f"(accum[0] * g_scale));
                gw[16] = _cvt_rn_f16x2_f32_32;
                uint32_t _cvt_rn_f16x2_f32_33;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_33) : "f"(accum[3] * g_scale), "f"(accum[2] * g_scale));
                gw[17] = _cvt_rn_f16x2_f32_33;
                uint32_t _cvt_rn_f16x2_f32_34;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_34) : "f"(accum[5] * g_scale), "f"(accum[4] * g_scale));
                gw[18] = _cvt_rn_f16x2_f32_34;
                uint32_t _cvt_rn_f16x2_f32_35;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_35) : "f"(accum[7] * g_scale), "f"(accum[6] * g_scale));
                gw[19] = _cvt_rn_f16x2_f32_35;
                uint32_t _cvt_rn_f16x2_f32_36;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_36) : "f"(accum[9] * g_scale), "f"(accum[8] * g_scale));
                gw[20] = _cvt_rn_f16x2_f32_36;
                uint32_t _cvt_rn_f16x2_f32_37;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_37) : "f"(accum[11] * g_scale), "f"(accum[10] * g_scale));
                gw[21] = _cvt_rn_f16x2_f32_37;
                uint32_t _cvt_rn_f16x2_f32_38;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_38) : "f"(accum[13] * g_scale), "f"(accum[12] * g_scale));
                gw[22] = _cvt_rn_f16x2_f32_38;
                uint32_t _cvt_rn_f16x2_f32_39;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_39) : "f"(accum[15] * g_scale), "f"(accum[14] * g_scale));
                gw[23] = _cvt_rn_f16x2_f32_39;
                uint32_t _cvt_rn_f16x2_f32_40;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_40) : "f"(accum[17] * g_scale), "f"(accum[16] * g_scale));
                gw[24] = _cvt_rn_f16x2_f32_40;
                uint32_t _cvt_rn_f16x2_f32_41;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_41) : "f"(accum[19] * g_scale), "f"(accum[18] * g_scale));
                gw[25] = _cvt_rn_f16x2_f32_41;
                uint32_t _cvt_rn_f16x2_f32_42;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_42) : "f"(accum[21] * g_scale), "f"(accum[20] * g_scale));
                gw[26] = _cvt_rn_f16x2_f32_42;
                uint32_t _cvt_rn_f16x2_f32_43;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_43) : "f"(accum[23] * g_scale), "f"(accum[22] * g_scale));
                gw[27] = _cvt_rn_f16x2_f32_43;
                uint32_t _cvt_rn_f16x2_f32_44;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_44) : "f"(accum[25] * g_scale), "f"(accum[24] * g_scale));
                gw[28] = _cvt_rn_f16x2_f32_44;
                uint32_t _cvt_rn_f16x2_f32_45;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_45) : "f"(accum[27] * g_scale), "f"(accum[26] * g_scale));
                gw[29] = _cvt_rn_f16x2_f32_45;
                uint32_t _cvt_rn_f16x2_f32_46;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_46) : "f"(accum[29] * g_scale), "f"(accum[28] * g_scale));
                gw[30] = _cvt_rn_f16x2_f32_46;
                uint32_t _cvt_rn_f16x2_f32_47;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_47) : "f"(accum[31] * g_scale), "f"(accum[30] * g_scale));
                gw[31] = _cvt_rn_f16x2_f32_47;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 160));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_48;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_48) : "f"(accum[1] * u_scale), "f"(accum[0] * u_scale));
                uw[16] = _cvt_rn_f16x2_f32_48;
                uint32_t _cvt_rn_f16x2_f32_49;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_49) : "f"(accum[3] * u_scale), "f"(accum[2] * u_scale));
                uw[17] = _cvt_rn_f16x2_f32_49;
                uint32_t _cvt_rn_f16x2_f32_50;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_50) : "f"(accum[5] * u_scale), "f"(accum[4] * u_scale));
                uw[18] = _cvt_rn_f16x2_f32_50;
                uint32_t _cvt_rn_f16x2_f32_51;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_51) : "f"(accum[7] * u_scale), "f"(accum[6] * u_scale));
                uw[19] = _cvt_rn_f16x2_f32_51;
                uint32_t _cvt_rn_f16x2_f32_52;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_52) : "f"(accum[9] * u_scale), "f"(accum[8] * u_scale));
                uw[20] = _cvt_rn_f16x2_f32_52;
                uint32_t _cvt_rn_f16x2_f32_53;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_53) : "f"(accum[11] * u_scale), "f"(accum[10] * u_scale));
                uw[21] = _cvt_rn_f16x2_f32_53;
                uint32_t _cvt_rn_f16x2_f32_54;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_54) : "f"(accum[13] * u_scale), "f"(accum[12] * u_scale));
                uw[22] = _cvt_rn_f16x2_f32_54;
                uint32_t _cvt_rn_f16x2_f32_55;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_55) : "f"(accum[15] * u_scale), "f"(accum[14] * u_scale));
                uw[23] = _cvt_rn_f16x2_f32_55;
                uint32_t _cvt_rn_f16x2_f32_56;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_56) : "f"(accum[17] * u_scale), "f"(accum[16] * u_scale));
                uw[24] = _cvt_rn_f16x2_f32_56;
                uint32_t _cvt_rn_f16x2_f32_57;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_57) : "f"(accum[19] * u_scale), "f"(accum[18] * u_scale));
                uw[25] = _cvt_rn_f16x2_f32_57;
                uint32_t _cvt_rn_f16x2_f32_58;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_58) : "f"(accum[21] * u_scale), "f"(accum[20] * u_scale));
                uw[26] = _cvt_rn_f16x2_f32_58;
                uint32_t _cvt_rn_f16x2_f32_59;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_59) : "f"(accum[23] * u_scale), "f"(accum[22] * u_scale));
                uw[27] = _cvt_rn_f16x2_f32_59;
                uint32_t _cvt_rn_f16x2_f32_60;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_60) : "f"(accum[25] * u_scale), "f"(accum[24] * u_scale));
                uw[28] = _cvt_rn_f16x2_f32_60;
                uint32_t _cvt_rn_f16x2_f32_61;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_61) : "f"(accum[27] * u_scale), "f"(accum[26] * u_scale));
                uw[29] = _cvt_rn_f16x2_f32_61;
                uint32_t _cvt_rn_f16x2_f32_62;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_62) : "f"(accum[29] * u_scale), "f"(accum[28] * u_scale));
                uw[30] = _cvt_rn_f16x2_f32_62;
                uint32_t _cvt_rn_f16x2_f32_63;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_63) : "f"(accum[31] * u_scale), "f"(accum[30] * u_scale));
                uw[31] = _cvt_rn_f16x2_f32_63;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 64));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_64;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_64) : "f"(accum[1] * g_scale), "f"(accum[0] * g_scale));
                gw[32] = _cvt_rn_f16x2_f32_64;
                uint32_t _cvt_rn_f16x2_f32_65;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_65) : "f"(accum[3] * g_scale), "f"(accum[2] * g_scale));
                gw[33] = _cvt_rn_f16x2_f32_65;
                uint32_t _cvt_rn_f16x2_f32_66;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_66) : "f"(accum[5] * g_scale), "f"(accum[4] * g_scale));
                gw[34] = _cvt_rn_f16x2_f32_66;
                uint32_t _cvt_rn_f16x2_f32_67;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_67) : "f"(accum[7] * g_scale), "f"(accum[6] * g_scale));
                gw[35] = _cvt_rn_f16x2_f32_67;
                uint32_t _cvt_rn_f16x2_f32_68;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_68) : "f"(accum[9] * g_scale), "f"(accum[8] * g_scale));
                gw[36] = _cvt_rn_f16x2_f32_68;
                uint32_t _cvt_rn_f16x2_f32_69;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_69) : "f"(accum[11] * g_scale), "f"(accum[10] * g_scale));
                gw[37] = _cvt_rn_f16x2_f32_69;
                uint32_t _cvt_rn_f16x2_f32_70;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_70) : "f"(accum[13] * g_scale), "f"(accum[12] * g_scale));
                gw[38] = _cvt_rn_f16x2_f32_70;
                uint32_t _cvt_rn_f16x2_f32_71;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_71) : "f"(accum[15] * g_scale), "f"(accum[14] * g_scale));
                gw[39] = _cvt_rn_f16x2_f32_71;
                uint32_t _cvt_rn_f16x2_f32_72;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_72) : "f"(accum[17] * g_scale), "f"(accum[16] * g_scale));
                gw[40] = _cvt_rn_f16x2_f32_72;
                uint32_t _cvt_rn_f16x2_f32_73;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_73) : "f"(accum[19] * g_scale), "f"(accum[18] * g_scale));
                gw[41] = _cvt_rn_f16x2_f32_73;
                uint32_t _cvt_rn_f16x2_f32_74;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_74) : "f"(accum[21] * g_scale), "f"(accum[20] * g_scale));
                gw[42] = _cvt_rn_f16x2_f32_74;
                uint32_t _cvt_rn_f16x2_f32_75;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_75) : "f"(accum[23] * g_scale), "f"(accum[22] * g_scale));
                gw[43] = _cvt_rn_f16x2_f32_75;
                uint32_t _cvt_rn_f16x2_f32_76;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_76) : "f"(accum[25] * g_scale), "f"(accum[24] * g_scale));
                gw[44] = _cvt_rn_f16x2_f32_76;
                uint32_t _cvt_rn_f16x2_f32_77;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_77) : "f"(accum[27] * g_scale), "f"(accum[26] * g_scale));
                gw[45] = _cvt_rn_f16x2_f32_77;
                uint32_t _cvt_rn_f16x2_f32_78;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_78) : "f"(accum[29] * g_scale), "f"(accum[28] * g_scale));
                gw[46] = _cvt_rn_f16x2_f32_78;
                uint32_t _cvt_rn_f16x2_f32_79;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_79) : "f"(accum[31] * g_scale), "f"(accum[30] * g_scale));
                gw[47] = _cvt_rn_f16x2_f32_79;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 192));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_80;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_80) : "f"(accum[1] * u_scale), "f"(accum[0] * u_scale));
                uw[32] = _cvt_rn_f16x2_f32_80;
                uint32_t _cvt_rn_f16x2_f32_81;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_81) : "f"(accum[3] * u_scale), "f"(accum[2] * u_scale));
                uw[33] = _cvt_rn_f16x2_f32_81;
                uint32_t _cvt_rn_f16x2_f32_82;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_82) : "f"(accum[5] * u_scale), "f"(accum[4] * u_scale));
                uw[34] = _cvt_rn_f16x2_f32_82;
                uint32_t _cvt_rn_f16x2_f32_83;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_83) : "f"(accum[7] * u_scale), "f"(accum[6] * u_scale));
                uw[35] = _cvt_rn_f16x2_f32_83;
                uint32_t _cvt_rn_f16x2_f32_84;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_84) : "f"(accum[9] * u_scale), "f"(accum[8] * u_scale));
                uw[36] = _cvt_rn_f16x2_f32_84;
                uint32_t _cvt_rn_f16x2_f32_85;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_85) : "f"(accum[11] * u_scale), "f"(accum[10] * u_scale));
                uw[37] = _cvt_rn_f16x2_f32_85;
                uint32_t _cvt_rn_f16x2_f32_86;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_86) : "f"(accum[13] * u_scale), "f"(accum[12] * u_scale));
                uw[38] = _cvt_rn_f16x2_f32_86;
                uint32_t _cvt_rn_f16x2_f32_87;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_87) : "f"(accum[15] * u_scale), "f"(accum[14] * u_scale));
                uw[39] = _cvt_rn_f16x2_f32_87;
                uint32_t _cvt_rn_f16x2_f32_88;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_88) : "f"(accum[17] * u_scale), "f"(accum[16] * u_scale));
                uw[40] = _cvt_rn_f16x2_f32_88;
                uint32_t _cvt_rn_f16x2_f32_89;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_89) : "f"(accum[19] * u_scale), "f"(accum[18] * u_scale));
                uw[41] = _cvt_rn_f16x2_f32_89;
                uint32_t _cvt_rn_f16x2_f32_90;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_90) : "f"(accum[21] * u_scale), "f"(accum[20] * u_scale));
                uw[42] = _cvt_rn_f16x2_f32_90;
                uint32_t _cvt_rn_f16x2_f32_91;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_91) : "f"(accum[23] * u_scale), "f"(accum[22] * u_scale));
                uw[43] = _cvt_rn_f16x2_f32_91;
                uint32_t _cvt_rn_f16x2_f32_92;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_92) : "f"(accum[25] * u_scale), "f"(accum[24] * u_scale));
                uw[44] = _cvt_rn_f16x2_f32_92;
                uint32_t _cvt_rn_f16x2_f32_93;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_93) : "f"(accum[27] * u_scale), "f"(accum[26] * u_scale));
                uw[45] = _cvt_rn_f16x2_f32_93;
                uint32_t _cvt_rn_f16x2_f32_94;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_94) : "f"(accum[29] * u_scale), "f"(accum[28] * u_scale));
                uw[46] = _cvt_rn_f16x2_f32_94;
                uint32_t _cvt_rn_f16x2_f32_95;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_95) : "f"(accum[31] * u_scale), "f"(accum[30] * u_scale));
                uw[47] = _cvt_rn_f16x2_f32_95;
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(accum[0]), "=f"(accum[1]), "=f"(accum[2]), "=f"(accum[3]), "=f"(accum[4]), "=f"(accum[5]), "=f"(accum[6]), "=f"(accum[7]), "=f"(accum[8]), "=f"(accum[9]), "=f"(accum[10]), "=f"(accum[11]), "=f"(accum[12]), "=f"(accum[13]), "=f"(accum[14]), "=f"(accum[15]), "=f"(accum[16]), "=f"(accum[17]), "=f"(accum[18]), "=f"(accum[19]), "=f"(accum[20]), "=f"(accum[21]), "=f"(accum[22]), "=f"(accum[23]), "=f"(accum[24]), "=f"(accum[25]), "=f"(accum[26]), "=f"(accum[27]), "=f"(accum[28]), "=f"(accum[29]), "=f"(accum[30]), "=f"(accum[31])
                    : "r"(lane_addr + 96));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                uint32_t _cvt_rn_f16x2_f32_96;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_96) : "f"(accum[1] * g_scale), "f"(accum[0] * g_scale));
                gw[48] = _cvt_rn_f16x2_f32_96;
                uint32_t _cvt_rn_f16x2_f32_97;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_97) : "f"(accum[3] * g_scale), "f"(accum[2] * g_scale));
                gw[49] = _cvt_rn_f16x2_f32_97;
                uint32_t _cvt_rn_f16x2_f32_98;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_98) : "f"(accum[5] * g_scale), "f"(accum[4] * g_scale));
                gw[50] = _cvt_rn_f16x2_f32_98;
                uint32_t _cvt_rn_f16x2_f32_99;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_99) : "f"(accum[7] * g_scale), "f"(accum[6] * g_scale));
                gw[51] = _cvt_rn_f16x2_f32_99;
                uint32_t _cvt_rn_f16x2_f32_100;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_100) : "f"(accum[9] * g_scale), "f"(accum[8] * g_scale));
                gw[52] = _cvt_rn_f16x2_f32_100;
                uint32_t _cvt_rn_f16x2_f32_101;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_101) : "f"(accum[11] * g_scale), "f"(accum[10] * g_scale));
                gw[53] = _cvt_rn_f16x2_f32_101;
                uint32_t _cvt_rn_f16x2_f32_102;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_102) : "f"(accum[13] * g_scale), "f"(accum[12] * g_scale));
                gw[54] = _cvt_rn_f16x2_f32_102;
                uint32_t _cvt_rn_f16x2_f32_103;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_103) : "f"(accum[15] * g_scale), "f"(accum[14] * g_scale));
                gw[55] = _cvt_rn_f16x2_f32_103;
                uint32_t _cvt_rn_f16x2_f32_104;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_104) : "f"(accum[17] * g_scale), "f"(accum[16] * g_scale));
                gw[56] = _cvt_rn_f16x2_f32_104;
                uint32_t _cvt_rn_f16x2_f32_105;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_105) : "f"(accum[19] * g_scale), "f"(accum[18] * g_scale));
                gw[57] = _cvt_rn_f16x2_f32_105;
                uint32_t _cvt_rn_f16x2_f32_106;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_106) : "f"(accum[21] * g_scale), "f"(accum[20] * g_scale));
                gw[58] = _cvt_rn_f16x2_f32_106;
                uint32_t _cvt_rn_f16x2_f32_107;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_107) : "f"(accum[23] * g_scale), "f"(accum[22] * g_scale));
                gw[59] = _cvt_rn_f16x2_f32_107;
                uint32_t _cvt_rn_f16x2_f32_108;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_108) : "f"(accum[25] * g_scale), "f"(accum[24] * g_scale));
                gw[60] = _cvt_rn_f16x2_f32_108;
                uint32_t _cvt_rn_f16x2_f32_109;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_109) : "f"(accum[27] * g_scale), "f"(accum[26] * g_scale));
                gw[61] = _cvt_rn_f16x2_f32_109;
                uint32_t _cvt_rn_f16x2_f32_110;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_110) : "f"(accum[29] * g_scale), "f"(accum[28] * g_scale));
                gw[62] = _cvt_rn_f16x2_f32_110;
                uint32_t _cvt_rn_f16x2_f32_111;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_111) : "f"(accum[31] * g_scale), "f"(accum[30] * g_scale));
                gw[63] = _cvt_rn_f16x2_f32_111;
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
                uint32_t _cvt_rn_f16x2_f32_112;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_112) : "f"(accum[1] * u_scale), "f"(accum[0] * u_scale));
                uw[48] = _cvt_rn_f16x2_f32_112;
                uint32_t _cvt_rn_f16x2_f32_113;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_113) : "f"(accum[3] * u_scale), "f"(accum[2] * u_scale));
                uw[49] = _cvt_rn_f16x2_f32_113;
                uint32_t _cvt_rn_f16x2_f32_114;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_114) : "f"(accum[5] * u_scale), "f"(accum[4] * u_scale));
                uw[50] = _cvt_rn_f16x2_f32_114;
                uint32_t _cvt_rn_f16x2_f32_115;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_115) : "f"(accum[7] * u_scale), "f"(accum[6] * u_scale));
                uw[51] = _cvt_rn_f16x2_f32_115;
                uint32_t _cvt_rn_f16x2_f32_116;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_116) : "f"(accum[9] * u_scale), "f"(accum[8] * u_scale));
                uw[52] = _cvt_rn_f16x2_f32_116;
                uint32_t _cvt_rn_f16x2_f32_117;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_117) : "f"(accum[11] * u_scale), "f"(accum[10] * u_scale));
                uw[53] = _cvt_rn_f16x2_f32_117;
                uint32_t _cvt_rn_f16x2_f32_118;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_118) : "f"(accum[13] * u_scale), "f"(accum[12] * u_scale));
                uw[54] = _cvt_rn_f16x2_f32_118;
                uint32_t _cvt_rn_f16x2_f32_119;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_119) : "f"(accum[15] * u_scale), "f"(accum[14] * u_scale));
                uw[55] = _cvt_rn_f16x2_f32_119;
                uint32_t _cvt_rn_f16x2_f32_120;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_120) : "f"(accum[17] * u_scale), "f"(accum[16] * u_scale));
                uw[56] = _cvt_rn_f16x2_f32_120;
                uint32_t _cvt_rn_f16x2_f32_121;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_121) : "f"(accum[19] * u_scale), "f"(accum[18] * u_scale));
                uw[57] = _cvt_rn_f16x2_f32_121;
                uint32_t _cvt_rn_f16x2_f32_122;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_122) : "f"(accum[21] * u_scale), "f"(accum[20] * u_scale));
                uw[58] = _cvt_rn_f16x2_f32_122;
                uint32_t _cvt_rn_f16x2_f32_123;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_123) : "f"(accum[23] * u_scale), "f"(accum[22] * u_scale));
                uw[59] = _cvt_rn_f16x2_f32_123;
                uint32_t _cvt_rn_f16x2_f32_124;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_124) : "f"(accum[25] * u_scale), "f"(accum[24] * u_scale));
                uw[60] = _cvt_rn_f16x2_f32_124;
                uint32_t _cvt_rn_f16x2_f32_125;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_125) : "f"(accum[27] * u_scale), "f"(accum[26] * u_scale));
                uw[61] = _cvt_rn_f16x2_f32_125;
                uint32_t _cvt_rn_f16x2_f32_126;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_126) : "f"(accum[29] * u_scale), "f"(accum[28] * u_scale));
                uw[62] = _cvt_rn_f16x2_f32_126;
                uint32_t _cvt_rn_f16x2_f32_127;
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(_cvt_rn_f16x2_f32_127) : "f"(accum[31] * u_scale), "f"(accum[30] * u_scale));
                uw[63] = _cvt_rn_f16x2_f32_127;
                _phase_acc_full ^= 1;
                bw[0] = gw[0];
                bw[1] = gw[1];
                bw[2] = gw[2];
                bw[3] = gw[3];
                bw[4] = gw[4];
                bw[5] = gw[5];
                bw[6] = gw[6];
                bw[7] = gw[7];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[0];
                bw[1] = uw[1];
                bw[2] = uw[2];
                bw[3] = uw[3];
                bw[4] = uw[4];
                bw[5] = uw[5];
                bw[6] = uw[6];
                bw[7] = uw[7];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_129;
                asm("neg.f32 %0, %1;" : "=f"(_neg_129) : "f"(gv[0]));
                float _exp_128 = expf(_neg_129);
                float den_0;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_0) : "f"(_exp_128), "f"(1.0f));
                float _fdiv_130 = __fdiv_rn(1.0f, den_0);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_130);
                float _neg_132;
                asm("neg.f32 %0, %1;" : "=f"(_neg_132) : "f"(gv[1]));
                float _exp_131 = expf(_neg_132);
                float den_1;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_1) : "f"(_exp_131), "f"(1.0f));
                float _fdiv_133 = __fdiv_rn(1.0f, den_1);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_133);
                float _neg_135;
                asm("neg.f32 %0, %1;" : "=f"(_neg_135) : "f"(gv[2]));
                float _exp_134 = expf(_neg_135);
                float den_2;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_2) : "f"(_exp_134), "f"(1.0f));
                float _fdiv_136 = __fdiv_rn(1.0f, den_2);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_136);
                float _neg_138;
                asm("neg.f32 %0, %1;" : "=f"(_neg_138) : "f"(gv[3]));
                float _exp_137 = expf(_neg_138);
                float den_3;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_3) : "f"(_exp_137), "f"(1.0f));
                float _fdiv_139 = __fdiv_rn(1.0f, den_3);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_139);
                float _neg_141;
                asm("neg.f32 %0, %1;" : "=f"(_neg_141) : "f"(gv[4]));
                float _exp_140 = expf(_neg_141);
                float den_4;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_4) : "f"(_exp_140), "f"(1.0f));
                float _fdiv_142 = __fdiv_rn(1.0f, den_4);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_142);
                float _neg_144;
                asm("neg.f32 %0, %1;" : "=f"(_neg_144) : "f"(gv[5]));
                float _exp_143 = expf(_neg_144);
                float den_5;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_5) : "f"(_exp_143), "f"(1.0f));
                float _fdiv_145 = __fdiv_rn(1.0f, den_5);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_145);
                float _neg_147;
                asm("neg.f32 %0, %1;" : "=f"(_neg_147) : "f"(gv[6]));
                float _exp_146 = expf(_neg_147);
                float den_6;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_6) : "f"(_exp_146), "f"(1.0f));
                float _fdiv_148 = __fdiv_rn(1.0f, den_6);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_148);
                float _neg_150;
                asm("neg.f32 %0, %1;" : "=f"(_neg_150) : "f"(gv[7]));
                float _exp_149 = expf(_neg_150);
                float den_7;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_7) : "f"(_exp_149), "f"(1.0f));
                float _fdiv_151 = __fdiv_rn(1.0f, den_7);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_151);
                float _neg_153;
                asm("neg.f32 %0, %1;" : "=f"(_neg_153) : "f"(gv[8]));
                float _exp_152 = expf(_neg_153);
                float den_8;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_8) : "f"(_exp_152), "f"(1.0f));
                float _fdiv_154 = __fdiv_rn(1.0f, den_8);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_154);
                float _neg_156;
                asm("neg.f32 %0, %1;" : "=f"(_neg_156) : "f"(gv[9]));
                float _exp_155 = expf(_neg_156);
                float den_9;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_9) : "f"(_exp_155), "f"(1.0f));
                float _fdiv_157 = __fdiv_rn(1.0f, den_9);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_157);
                float _neg_159;
                asm("neg.f32 %0, %1;" : "=f"(_neg_159) : "f"(gv[10]));
                float _exp_158 = expf(_neg_159);
                float den_10;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_10) : "f"(_exp_158), "f"(1.0f));
                float _fdiv_160 = __fdiv_rn(1.0f, den_10);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_160);
                float _neg_162;
                asm("neg.f32 %0, %1;" : "=f"(_neg_162) : "f"(gv[11]));
                float _exp_161 = expf(_neg_162);
                float den_11;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_11) : "f"(_exp_161), "f"(1.0f));
                float _fdiv_163 = __fdiv_rn(1.0f, den_11);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_163);
                float _neg_165;
                asm("neg.f32 %0, %1;" : "=f"(_neg_165) : "f"(gv[12]));
                float _exp_164 = expf(_neg_165);
                float den_12;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_12) : "f"(_exp_164), "f"(1.0f));
                float _fdiv_166 = __fdiv_rn(1.0f, den_12);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_166);
                float _neg_168;
                asm("neg.f32 %0, %1;" : "=f"(_neg_168) : "f"(gv[13]));
                float _exp_167 = expf(_neg_168);
                float den_13;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_13) : "f"(_exp_167), "f"(1.0f));
                float _fdiv_169 = __fdiv_rn(1.0f, den_13);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_169);
                float _neg_171;
                asm("neg.f32 %0, %1;" : "=f"(_neg_171) : "f"(gv[14]));
                float _exp_170 = expf(_neg_171);
                float den_14;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_14) : "f"(_exp_170), "f"(1.0f));
                float _fdiv_172 = __fdiv_rn(1.0f, den_14);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_172);
                float _neg_174;
                asm("neg.f32 %0, %1;" : "=f"(_neg_174) : "f"(gv[15]));
                float _exp_173 = expf(_neg_174);
                float den_15;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_15) : "f"(_exp_173), "f"(1.0f));
                float _fdiv_175 = __fdiv_rn(1.0f, den_15);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_175);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_0 = 0.0f;
                float _abs_176;
                asm("abs.f32 %0, %1;" : "=f"(_abs_176) : "f"(gv[0]));
                q_amax_0 = max_noftz(q_amax_0, _abs_176);
                float _abs_177;
                asm("abs.f32 %0, %1;" : "=f"(_abs_177) : "f"(gv[1]));
                q_amax_0 = max_noftz(q_amax_0, _abs_177);
                float _abs_178;
                asm("abs.f32 %0, %1;" : "=f"(_abs_178) : "f"(gv[2]));
                q_amax_0 = max_noftz(q_amax_0, _abs_178);
                float _abs_179;
                asm("abs.f32 %0, %1;" : "=f"(_abs_179) : "f"(gv[3]));
                q_amax_0 = max_noftz(q_amax_0, _abs_179);
                float _abs_180;
                asm("abs.f32 %0, %1;" : "=f"(_abs_180) : "f"(gv[4]));
                q_amax_0 = max_noftz(q_amax_0, _abs_180);
                float _abs_181;
                asm("abs.f32 %0, %1;" : "=f"(_abs_181) : "f"(gv[5]));
                q_amax_0 = max_noftz(q_amax_0, _abs_181);
                float _abs_182;
                asm("abs.f32 %0, %1;" : "=f"(_abs_182) : "f"(gv[6]));
                q_amax_0 = max_noftz(q_amax_0, _abs_182);
                float _abs_183;
                asm("abs.f32 %0, %1;" : "=f"(_abs_183) : "f"(gv[7]));
                q_amax_0 = max_noftz(q_amax_0, _abs_183);
                float _abs_184;
                asm("abs.f32 %0, %1;" : "=f"(_abs_184) : "f"(gv[8]));
                q_amax_0 = max_noftz(q_amax_0, _abs_184);
                float _abs_185;
                asm("abs.f32 %0, %1;" : "=f"(_abs_185) : "f"(gv[9]));
                q_amax_0 = max_noftz(q_amax_0, _abs_185);
                float _abs_186;
                asm("abs.f32 %0, %1;" : "=f"(_abs_186) : "f"(gv[10]));
                q_amax_0 = max_noftz(q_amax_0, _abs_186);
                float _abs_187;
                asm("abs.f32 %0, %1;" : "=f"(_abs_187) : "f"(gv[11]));
                q_amax_0 = max_noftz(q_amax_0, _abs_187);
                float _abs_188;
                asm("abs.f32 %0, %1;" : "=f"(_abs_188) : "f"(gv[12]));
                q_amax_0 = max_noftz(q_amax_0, _abs_188);
                float _abs_189;
                asm("abs.f32 %0, %1;" : "=f"(_abs_189) : "f"(gv[13]));
                q_amax_0 = max_noftz(q_amax_0, _abs_189);
                float _abs_190;
                asm("abs.f32 %0, %1;" : "=f"(_abs_190) : "f"(gv[14]));
                q_amax_0 = max_noftz(q_amax_0, _abs_190);
                float _abs_191;
                asm("abs.f32 %0, %1;" : "=f"(_abs_191) : "f"(gv[15]));
                q_amax_0 = max_noftz(q_amax_0, _abs_191);
                float q_v_0 = __fdiv_rn(q_amax_0, q_den);
                uint16_t q_sf_pair_0;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_0) : "f"(0.0f), "f"(q_v_0));
                unsigned int q_sf_byte_0 = (unsigned int)q_sf_pair_0 & 255;
                uint16_t _e4m3x2_decode_193 = (uint16_t)(q_sf_byte_0 & 0xFFu);
                uint32_t _f16x2_decode_193;
                float _fp8_e4m3_decode_192;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_193) : "h"(_e4m3x2_decode_193));
                uint16_t _f16_decode_193 = (uint16_t)_f16x2_decode_193;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_192) : "h"(_f16_decode_193));
                float q_scale_0;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_0) : "f"(_fp8_e4m3_decode_192), "f"(q_g));
                float _fdiv_194 = __fdiv_rn(1.0f, q_scale_0);
                float q_rcp_0 = ((q_sf_byte_0 != 0) ? _fdiv_194 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_0);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_0);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_0);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_0);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_0);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_0);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_0);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_0);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_0);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_0);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_0);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_0);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_0);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_0);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_0);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_0);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[0] = block_codes[0];
                codes[1] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8)) + (0)) = (unsigned char)(q_sf_byte_0);
                }
                bw[0] = gw[8];
                bw[1] = gw[9];
                bw[2] = gw[10];
                bw[3] = gw[11];
                bw[4] = gw[12];
                bw[5] = gw[13];
                bw[6] = gw[14];
                bw[7] = gw[15];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[8];
                bw[1] = uw[9];
                bw[2] = uw[10];
                bw[3] = uw[11];
                bw[4] = uw[12];
                bw[5] = uw[13];
                bw[6] = uw[14];
                bw[7] = uw[15];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_196;
                asm("neg.f32 %0, %1;" : "=f"(_neg_196) : "f"(gv[0]));
                float _exp_195 = expf(_neg_196);
                float den_16;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_16) : "f"(_exp_195), "f"(1.0f));
                float _fdiv_197 = __fdiv_rn(1.0f, den_16);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_197);
                float _neg_199;
                asm("neg.f32 %0, %1;" : "=f"(_neg_199) : "f"(gv[1]));
                float _exp_198 = expf(_neg_199);
                float den_17;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_17) : "f"(_exp_198), "f"(1.0f));
                float _fdiv_200 = __fdiv_rn(1.0f, den_17);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_200);
                float _neg_202;
                asm("neg.f32 %0, %1;" : "=f"(_neg_202) : "f"(gv[2]));
                float _exp_201 = expf(_neg_202);
                float den_18;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_18) : "f"(_exp_201), "f"(1.0f));
                float _fdiv_203 = __fdiv_rn(1.0f, den_18);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_203);
                float _neg_205;
                asm("neg.f32 %0, %1;" : "=f"(_neg_205) : "f"(gv[3]));
                float _exp_204 = expf(_neg_205);
                float den_19;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_19) : "f"(_exp_204), "f"(1.0f));
                float _fdiv_206 = __fdiv_rn(1.0f, den_19);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_206);
                float _neg_208;
                asm("neg.f32 %0, %1;" : "=f"(_neg_208) : "f"(gv[4]));
                float _exp_207 = expf(_neg_208);
                float den_20;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_20) : "f"(_exp_207), "f"(1.0f));
                float _fdiv_209 = __fdiv_rn(1.0f, den_20);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_209);
                float _neg_211;
                asm("neg.f32 %0, %1;" : "=f"(_neg_211) : "f"(gv[5]));
                float _exp_210 = expf(_neg_211);
                float den_21;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_21) : "f"(_exp_210), "f"(1.0f));
                float _fdiv_212 = __fdiv_rn(1.0f, den_21);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_212);
                float _neg_214;
                asm("neg.f32 %0, %1;" : "=f"(_neg_214) : "f"(gv[6]));
                float _exp_213 = expf(_neg_214);
                float den_22;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_22) : "f"(_exp_213), "f"(1.0f));
                float _fdiv_215 = __fdiv_rn(1.0f, den_22);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_215);
                float _neg_217;
                asm("neg.f32 %0, %1;" : "=f"(_neg_217) : "f"(gv[7]));
                float _exp_216 = expf(_neg_217);
                float den_23;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_23) : "f"(_exp_216), "f"(1.0f));
                float _fdiv_218 = __fdiv_rn(1.0f, den_23);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_218);
                float _neg_220;
                asm("neg.f32 %0, %1;" : "=f"(_neg_220) : "f"(gv[8]));
                float _exp_219 = expf(_neg_220);
                float den_24;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_24) : "f"(_exp_219), "f"(1.0f));
                float _fdiv_221 = __fdiv_rn(1.0f, den_24);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_221);
                float _neg_223;
                asm("neg.f32 %0, %1;" : "=f"(_neg_223) : "f"(gv[9]));
                float _exp_222 = expf(_neg_223);
                float den_25;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_25) : "f"(_exp_222), "f"(1.0f));
                float _fdiv_224 = __fdiv_rn(1.0f, den_25);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_224);
                float _neg_226;
                asm("neg.f32 %0, %1;" : "=f"(_neg_226) : "f"(gv[10]));
                float _exp_225 = expf(_neg_226);
                float den_26;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_26) : "f"(_exp_225), "f"(1.0f));
                float _fdiv_227 = __fdiv_rn(1.0f, den_26);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_227);
                float _neg_229;
                asm("neg.f32 %0, %1;" : "=f"(_neg_229) : "f"(gv[11]));
                float _exp_228 = expf(_neg_229);
                float den_27;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_27) : "f"(_exp_228), "f"(1.0f));
                float _fdiv_230 = __fdiv_rn(1.0f, den_27);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_230);
                float _neg_232;
                asm("neg.f32 %0, %1;" : "=f"(_neg_232) : "f"(gv[12]));
                float _exp_231 = expf(_neg_232);
                float den_28;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_28) : "f"(_exp_231), "f"(1.0f));
                float _fdiv_233 = __fdiv_rn(1.0f, den_28);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_233);
                float _neg_235;
                asm("neg.f32 %0, %1;" : "=f"(_neg_235) : "f"(gv[13]));
                float _exp_234 = expf(_neg_235);
                float den_29;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_29) : "f"(_exp_234), "f"(1.0f));
                float _fdiv_236 = __fdiv_rn(1.0f, den_29);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_236);
                float _neg_238;
                asm("neg.f32 %0, %1;" : "=f"(_neg_238) : "f"(gv[14]));
                float _exp_237 = expf(_neg_238);
                float den_30;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_30) : "f"(_exp_237), "f"(1.0f));
                float _fdiv_239 = __fdiv_rn(1.0f, den_30);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_239);
                float _neg_241;
                asm("neg.f32 %0, %1;" : "=f"(_neg_241) : "f"(gv[15]));
                float _exp_240 = expf(_neg_241);
                float den_31;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_31) : "f"(_exp_240), "f"(1.0f));
                float _fdiv_242 = __fdiv_rn(1.0f, den_31);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_242);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_1 = 0.0f;
                float _abs_243;
                asm("abs.f32 %0, %1;" : "=f"(_abs_243) : "f"(gv[0]));
                q_amax_1 = max_noftz(q_amax_1, _abs_243);
                float _abs_244;
                asm("abs.f32 %0, %1;" : "=f"(_abs_244) : "f"(gv[1]));
                q_amax_1 = max_noftz(q_amax_1, _abs_244);
                float _abs_245;
                asm("abs.f32 %0, %1;" : "=f"(_abs_245) : "f"(gv[2]));
                q_amax_1 = max_noftz(q_amax_1, _abs_245);
                float _abs_246;
                asm("abs.f32 %0, %1;" : "=f"(_abs_246) : "f"(gv[3]));
                q_amax_1 = max_noftz(q_amax_1, _abs_246);
                float _abs_247;
                asm("abs.f32 %0, %1;" : "=f"(_abs_247) : "f"(gv[4]));
                q_amax_1 = max_noftz(q_amax_1, _abs_247);
                float _abs_248;
                asm("abs.f32 %0, %1;" : "=f"(_abs_248) : "f"(gv[5]));
                q_amax_1 = max_noftz(q_amax_1, _abs_248);
                float _abs_249;
                asm("abs.f32 %0, %1;" : "=f"(_abs_249) : "f"(gv[6]));
                q_amax_1 = max_noftz(q_amax_1, _abs_249);
                float _abs_250;
                asm("abs.f32 %0, %1;" : "=f"(_abs_250) : "f"(gv[7]));
                q_amax_1 = max_noftz(q_amax_1, _abs_250);
                float _abs_251;
                asm("abs.f32 %0, %1;" : "=f"(_abs_251) : "f"(gv[8]));
                q_amax_1 = max_noftz(q_amax_1, _abs_251);
                float _abs_252;
                asm("abs.f32 %0, %1;" : "=f"(_abs_252) : "f"(gv[9]));
                q_amax_1 = max_noftz(q_amax_1, _abs_252);
                float _abs_253;
                asm("abs.f32 %0, %1;" : "=f"(_abs_253) : "f"(gv[10]));
                q_amax_1 = max_noftz(q_amax_1, _abs_253);
                float _abs_254;
                asm("abs.f32 %0, %1;" : "=f"(_abs_254) : "f"(gv[11]));
                q_amax_1 = max_noftz(q_amax_1, _abs_254);
                float _abs_255;
                asm("abs.f32 %0, %1;" : "=f"(_abs_255) : "f"(gv[12]));
                q_amax_1 = max_noftz(q_amax_1, _abs_255);
                float _abs_256;
                asm("abs.f32 %0, %1;" : "=f"(_abs_256) : "f"(gv[13]));
                q_amax_1 = max_noftz(q_amax_1, _abs_256);
                float _abs_257;
                asm("abs.f32 %0, %1;" : "=f"(_abs_257) : "f"(gv[14]));
                q_amax_1 = max_noftz(q_amax_1, _abs_257);
                float _abs_258;
                asm("abs.f32 %0, %1;" : "=f"(_abs_258) : "f"(gv[15]));
                q_amax_1 = max_noftz(q_amax_1, _abs_258);
                float q_v_1 = __fdiv_rn(q_amax_1, q_den);
                uint16_t q_sf_pair_1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_1) : "f"(0.0f), "f"(q_v_1));
                unsigned int q_sf_byte_1 = (unsigned int)q_sf_pair_1 & 255;
                uint16_t _e4m3x2_decode_260 = (uint16_t)(q_sf_byte_1 & 0xFFu);
                uint32_t _f16x2_decode_260;
                float _fp8_e4m3_decode_259;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_260) : "h"(_e4m3x2_decode_260));
                uint16_t _f16_decode_260 = (uint16_t)_f16x2_decode_260;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_259) : "h"(_f16_decode_260));
                float q_scale_1;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_1) : "f"(_fp8_e4m3_decode_259), "f"(q_g));
                float _fdiv_261 = __fdiv_rn(1.0f, q_scale_1);
                float q_rcp_1 = ((q_sf_byte_1 != 0) ? _fdiv_261 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_1);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_1);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_1);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_1);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_1);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_1);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_1);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_1);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_1);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_1);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_1);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_1);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_1);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_1);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_1);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_1);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[2] = block_codes[0];
                codes[3] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 1)) + (0)) = (unsigned char)(q_sf_byte_1);
                }
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.b32 [%0], {%1, %2, %3, %4}; }" :: "l"(packed + (row * 2176 + f_tile_5 * 16)), "r"(codes[(0) + 0]), "r"(codes[(0) + 1]), "r"(codes[(0) + 2]), "r"(codes[(0) + 3]), "r"((unsigned int)(row < M)) : "memory");
                bw[0] = gw[16];
                bw[1] = gw[17];
                bw[2] = gw[18];
                bw[3] = gw[19];
                bw[4] = gw[20];
                bw[5] = gw[21];
                bw[6] = gw[22];
                bw[7] = gw[23];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[16];
                bw[1] = uw[17];
                bw[2] = uw[18];
                bw[3] = uw[19];
                bw[4] = uw[20];
                bw[5] = uw[21];
                bw[6] = uw[22];
                bw[7] = uw[23];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_263;
                asm("neg.f32 %0, %1;" : "=f"(_neg_263) : "f"(gv[0]));
                float _exp_262 = expf(_neg_263);
                float den_32;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_32) : "f"(_exp_262), "f"(1.0f));
                float _fdiv_264 = __fdiv_rn(1.0f, den_32);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_264);
                float _neg_266;
                asm("neg.f32 %0, %1;" : "=f"(_neg_266) : "f"(gv[1]));
                float _exp_265 = expf(_neg_266);
                float den_33;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_33) : "f"(_exp_265), "f"(1.0f));
                float _fdiv_267 = __fdiv_rn(1.0f, den_33);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_267);
                float _neg_269;
                asm("neg.f32 %0, %1;" : "=f"(_neg_269) : "f"(gv[2]));
                float _exp_268 = expf(_neg_269);
                float den_34;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_34) : "f"(_exp_268), "f"(1.0f));
                float _fdiv_270 = __fdiv_rn(1.0f, den_34);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_270);
                float _neg_272;
                asm("neg.f32 %0, %1;" : "=f"(_neg_272) : "f"(gv[3]));
                float _exp_271 = expf(_neg_272);
                float den_35;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_35) : "f"(_exp_271), "f"(1.0f));
                float _fdiv_273 = __fdiv_rn(1.0f, den_35);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_273);
                float _neg_275;
                asm("neg.f32 %0, %1;" : "=f"(_neg_275) : "f"(gv[4]));
                float _exp_274 = expf(_neg_275);
                float den_36;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_36) : "f"(_exp_274), "f"(1.0f));
                float _fdiv_276 = __fdiv_rn(1.0f, den_36);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_276);
                float _neg_278;
                asm("neg.f32 %0, %1;" : "=f"(_neg_278) : "f"(gv[5]));
                float _exp_277 = expf(_neg_278);
                float den_37;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_37) : "f"(_exp_277), "f"(1.0f));
                float _fdiv_279 = __fdiv_rn(1.0f, den_37);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_279);
                float _neg_281;
                asm("neg.f32 %0, %1;" : "=f"(_neg_281) : "f"(gv[6]));
                float _exp_280 = expf(_neg_281);
                float den_38;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_38) : "f"(_exp_280), "f"(1.0f));
                float _fdiv_282 = __fdiv_rn(1.0f, den_38);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_282);
                float _neg_284;
                asm("neg.f32 %0, %1;" : "=f"(_neg_284) : "f"(gv[7]));
                float _exp_283 = expf(_neg_284);
                float den_39;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_39) : "f"(_exp_283), "f"(1.0f));
                float _fdiv_285 = __fdiv_rn(1.0f, den_39);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_285);
                float _neg_287;
                asm("neg.f32 %0, %1;" : "=f"(_neg_287) : "f"(gv[8]));
                float _exp_286 = expf(_neg_287);
                float den_40;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_40) : "f"(_exp_286), "f"(1.0f));
                float _fdiv_288 = __fdiv_rn(1.0f, den_40);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_288);
                float _neg_290;
                asm("neg.f32 %0, %1;" : "=f"(_neg_290) : "f"(gv[9]));
                float _exp_289 = expf(_neg_290);
                float den_41;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_41) : "f"(_exp_289), "f"(1.0f));
                float _fdiv_291 = __fdiv_rn(1.0f, den_41);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_291);
                float _neg_293;
                asm("neg.f32 %0, %1;" : "=f"(_neg_293) : "f"(gv[10]));
                float _exp_292 = expf(_neg_293);
                float den_42;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_42) : "f"(_exp_292), "f"(1.0f));
                float _fdiv_294 = __fdiv_rn(1.0f, den_42);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_294);
                float _neg_296;
                asm("neg.f32 %0, %1;" : "=f"(_neg_296) : "f"(gv[11]));
                float _exp_295 = expf(_neg_296);
                float den_43;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_43) : "f"(_exp_295), "f"(1.0f));
                float _fdiv_297 = __fdiv_rn(1.0f, den_43);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_297);
                float _neg_299;
                asm("neg.f32 %0, %1;" : "=f"(_neg_299) : "f"(gv[12]));
                float _exp_298 = expf(_neg_299);
                float den_44;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_44) : "f"(_exp_298), "f"(1.0f));
                float _fdiv_300 = __fdiv_rn(1.0f, den_44);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_300);
                float _neg_302;
                asm("neg.f32 %0, %1;" : "=f"(_neg_302) : "f"(gv[13]));
                float _exp_301 = expf(_neg_302);
                float den_45;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_45) : "f"(_exp_301), "f"(1.0f));
                float _fdiv_303 = __fdiv_rn(1.0f, den_45);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_303);
                float _neg_305;
                asm("neg.f32 %0, %1;" : "=f"(_neg_305) : "f"(gv[14]));
                float _exp_304 = expf(_neg_305);
                float den_46;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_46) : "f"(_exp_304), "f"(1.0f));
                float _fdiv_306 = __fdiv_rn(1.0f, den_46);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_306);
                float _neg_308;
                asm("neg.f32 %0, %1;" : "=f"(_neg_308) : "f"(gv[15]));
                float _exp_307 = expf(_neg_308);
                float den_47;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_47) : "f"(_exp_307), "f"(1.0f));
                float _fdiv_309 = __fdiv_rn(1.0f, den_47);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_309);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_2 = 0.0f;
                float _abs_310;
                asm("abs.f32 %0, %1;" : "=f"(_abs_310) : "f"(gv[0]));
                q_amax_2 = max_noftz(q_amax_2, _abs_310);
                float _abs_311;
                asm("abs.f32 %0, %1;" : "=f"(_abs_311) : "f"(gv[1]));
                q_amax_2 = max_noftz(q_amax_2, _abs_311);
                float _abs_312;
                asm("abs.f32 %0, %1;" : "=f"(_abs_312) : "f"(gv[2]));
                q_amax_2 = max_noftz(q_amax_2, _abs_312);
                float _abs_313;
                asm("abs.f32 %0, %1;" : "=f"(_abs_313) : "f"(gv[3]));
                q_amax_2 = max_noftz(q_amax_2, _abs_313);
                float _abs_314;
                asm("abs.f32 %0, %1;" : "=f"(_abs_314) : "f"(gv[4]));
                q_amax_2 = max_noftz(q_amax_2, _abs_314);
                float _abs_315;
                asm("abs.f32 %0, %1;" : "=f"(_abs_315) : "f"(gv[5]));
                q_amax_2 = max_noftz(q_amax_2, _abs_315);
                float _abs_316;
                asm("abs.f32 %0, %1;" : "=f"(_abs_316) : "f"(gv[6]));
                q_amax_2 = max_noftz(q_amax_2, _abs_316);
                float _abs_317;
                asm("abs.f32 %0, %1;" : "=f"(_abs_317) : "f"(gv[7]));
                q_amax_2 = max_noftz(q_amax_2, _abs_317);
                float _abs_318;
                asm("abs.f32 %0, %1;" : "=f"(_abs_318) : "f"(gv[8]));
                q_amax_2 = max_noftz(q_amax_2, _abs_318);
                float _abs_319;
                asm("abs.f32 %0, %1;" : "=f"(_abs_319) : "f"(gv[9]));
                q_amax_2 = max_noftz(q_amax_2, _abs_319);
                float _abs_320;
                asm("abs.f32 %0, %1;" : "=f"(_abs_320) : "f"(gv[10]));
                q_amax_2 = max_noftz(q_amax_2, _abs_320);
                float _abs_321;
                asm("abs.f32 %0, %1;" : "=f"(_abs_321) : "f"(gv[11]));
                q_amax_2 = max_noftz(q_amax_2, _abs_321);
                float _abs_322;
                asm("abs.f32 %0, %1;" : "=f"(_abs_322) : "f"(gv[12]));
                q_amax_2 = max_noftz(q_amax_2, _abs_322);
                float _abs_323;
                asm("abs.f32 %0, %1;" : "=f"(_abs_323) : "f"(gv[13]));
                q_amax_2 = max_noftz(q_amax_2, _abs_323);
                float _abs_324;
                asm("abs.f32 %0, %1;" : "=f"(_abs_324) : "f"(gv[14]));
                q_amax_2 = max_noftz(q_amax_2, _abs_324);
                float _abs_325;
                asm("abs.f32 %0, %1;" : "=f"(_abs_325) : "f"(gv[15]));
                q_amax_2 = max_noftz(q_amax_2, _abs_325);
                float q_v_2 = __fdiv_rn(q_amax_2, q_den);
                uint16_t q_sf_pair_2;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_2) : "f"(0.0f), "f"(q_v_2));
                unsigned int q_sf_byte_2 = (unsigned int)q_sf_pair_2 & 255;
                uint16_t _e4m3x2_decode_327 = (uint16_t)(q_sf_byte_2 & 0xFFu);
                uint32_t _f16x2_decode_327;
                float _fp8_e4m3_decode_326;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_327) : "h"(_e4m3x2_decode_327));
                uint16_t _f16_decode_327 = (uint16_t)_f16x2_decode_327;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_326) : "h"(_f16_decode_327));
                float q_scale_2;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_2) : "f"(_fp8_e4m3_decode_326), "f"(q_g));
                float _fdiv_328 = __fdiv_rn(1.0f, q_scale_2);
                float q_rcp_2 = ((q_sf_byte_2 != 0) ? _fdiv_328 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_2);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_2);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_2);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_2);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_2);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_2);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_2);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_2);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_2);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_2);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_2);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_2);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_2);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_2);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_2);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_2);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[0] = block_codes[0];
                codes[1] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 2)) + (0)) = (unsigned char)(q_sf_byte_2);
                }
                bw[0] = gw[24];
                bw[1] = gw[25];
                bw[2] = gw[26];
                bw[3] = gw[27];
                bw[4] = gw[28];
                bw[5] = gw[29];
                bw[6] = gw[30];
                bw[7] = gw[31];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[24];
                bw[1] = uw[25];
                bw[2] = uw[26];
                bw[3] = uw[27];
                bw[4] = uw[28];
                bw[5] = uw[29];
                bw[6] = uw[30];
                bw[7] = uw[31];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_330;
                asm("neg.f32 %0, %1;" : "=f"(_neg_330) : "f"(gv[0]));
                float _exp_329 = expf(_neg_330);
                float den_48;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_48) : "f"(_exp_329), "f"(1.0f));
                float _fdiv_331 = __fdiv_rn(1.0f, den_48);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_331);
                float _neg_333;
                asm("neg.f32 %0, %1;" : "=f"(_neg_333) : "f"(gv[1]));
                float _exp_332 = expf(_neg_333);
                float den_49;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_49) : "f"(_exp_332), "f"(1.0f));
                float _fdiv_334 = __fdiv_rn(1.0f, den_49);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_334);
                float _neg_336;
                asm("neg.f32 %0, %1;" : "=f"(_neg_336) : "f"(gv[2]));
                float _exp_335 = expf(_neg_336);
                float den_50;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_50) : "f"(_exp_335), "f"(1.0f));
                float _fdiv_337 = __fdiv_rn(1.0f, den_50);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_337);
                float _neg_339;
                asm("neg.f32 %0, %1;" : "=f"(_neg_339) : "f"(gv[3]));
                float _exp_338 = expf(_neg_339);
                float den_51;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_51) : "f"(_exp_338), "f"(1.0f));
                float _fdiv_340 = __fdiv_rn(1.0f, den_51);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_340);
                float _neg_342;
                asm("neg.f32 %0, %1;" : "=f"(_neg_342) : "f"(gv[4]));
                float _exp_341 = expf(_neg_342);
                float den_52;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_52) : "f"(_exp_341), "f"(1.0f));
                float _fdiv_343 = __fdiv_rn(1.0f, den_52);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_343);
                float _neg_345;
                asm("neg.f32 %0, %1;" : "=f"(_neg_345) : "f"(gv[5]));
                float _exp_344 = expf(_neg_345);
                float den_53;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_53) : "f"(_exp_344), "f"(1.0f));
                float _fdiv_346 = __fdiv_rn(1.0f, den_53);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_346);
                float _neg_348;
                asm("neg.f32 %0, %1;" : "=f"(_neg_348) : "f"(gv[6]));
                float _exp_347 = expf(_neg_348);
                float den_54;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_54) : "f"(_exp_347), "f"(1.0f));
                float _fdiv_349 = __fdiv_rn(1.0f, den_54);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_349);
                float _neg_351;
                asm("neg.f32 %0, %1;" : "=f"(_neg_351) : "f"(gv[7]));
                float _exp_350 = expf(_neg_351);
                float den_55;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_55) : "f"(_exp_350), "f"(1.0f));
                float _fdiv_352 = __fdiv_rn(1.0f, den_55);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_352);
                float _neg_354;
                asm("neg.f32 %0, %1;" : "=f"(_neg_354) : "f"(gv[8]));
                float _exp_353 = expf(_neg_354);
                float den_56;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_56) : "f"(_exp_353), "f"(1.0f));
                float _fdiv_355 = __fdiv_rn(1.0f, den_56);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_355);
                float _neg_357;
                asm("neg.f32 %0, %1;" : "=f"(_neg_357) : "f"(gv[9]));
                float _exp_356 = expf(_neg_357);
                float den_57;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_57) : "f"(_exp_356), "f"(1.0f));
                float _fdiv_358 = __fdiv_rn(1.0f, den_57);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_358);
                float _neg_360;
                asm("neg.f32 %0, %1;" : "=f"(_neg_360) : "f"(gv[10]));
                float _exp_359 = expf(_neg_360);
                float den_58;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_58) : "f"(_exp_359), "f"(1.0f));
                float _fdiv_361 = __fdiv_rn(1.0f, den_58);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_361);
                float _neg_363;
                asm("neg.f32 %0, %1;" : "=f"(_neg_363) : "f"(gv[11]));
                float _exp_362 = expf(_neg_363);
                float den_59;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_59) : "f"(_exp_362), "f"(1.0f));
                float _fdiv_364 = __fdiv_rn(1.0f, den_59);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_364);
                float _neg_366;
                asm("neg.f32 %0, %1;" : "=f"(_neg_366) : "f"(gv[12]));
                float _exp_365 = expf(_neg_366);
                float den_60;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_60) : "f"(_exp_365), "f"(1.0f));
                float _fdiv_367 = __fdiv_rn(1.0f, den_60);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_367);
                float _neg_369;
                asm("neg.f32 %0, %1;" : "=f"(_neg_369) : "f"(gv[13]));
                float _exp_368 = expf(_neg_369);
                float den_61;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_61) : "f"(_exp_368), "f"(1.0f));
                float _fdiv_370 = __fdiv_rn(1.0f, den_61);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_370);
                float _neg_372;
                asm("neg.f32 %0, %1;" : "=f"(_neg_372) : "f"(gv[14]));
                float _exp_371 = expf(_neg_372);
                float den_62;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_62) : "f"(_exp_371), "f"(1.0f));
                float _fdiv_373 = __fdiv_rn(1.0f, den_62);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_373);
                float _neg_375;
                asm("neg.f32 %0, %1;" : "=f"(_neg_375) : "f"(gv[15]));
                float _exp_374 = expf(_neg_375);
                float den_63;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_63) : "f"(_exp_374), "f"(1.0f));
                float _fdiv_376 = __fdiv_rn(1.0f, den_63);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_376);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_3 = 0.0f;
                float _abs_377;
                asm("abs.f32 %0, %1;" : "=f"(_abs_377) : "f"(gv[0]));
                q_amax_3 = max_noftz(q_amax_3, _abs_377);
                float _abs_378;
                asm("abs.f32 %0, %1;" : "=f"(_abs_378) : "f"(gv[1]));
                q_amax_3 = max_noftz(q_amax_3, _abs_378);
                float _abs_379;
                asm("abs.f32 %0, %1;" : "=f"(_abs_379) : "f"(gv[2]));
                q_amax_3 = max_noftz(q_amax_3, _abs_379);
                float _abs_380;
                asm("abs.f32 %0, %1;" : "=f"(_abs_380) : "f"(gv[3]));
                q_amax_3 = max_noftz(q_amax_3, _abs_380);
                float _abs_381;
                asm("abs.f32 %0, %1;" : "=f"(_abs_381) : "f"(gv[4]));
                q_amax_3 = max_noftz(q_amax_3, _abs_381);
                float _abs_382;
                asm("abs.f32 %0, %1;" : "=f"(_abs_382) : "f"(gv[5]));
                q_amax_3 = max_noftz(q_amax_3, _abs_382);
                float _abs_383;
                asm("abs.f32 %0, %1;" : "=f"(_abs_383) : "f"(gv[6]));
                q_amax_3 = max_noftz(q_amax_3, _abs_383);
                float _abs_384;
                asm("abs.f32 %0, %1;" : "=f"(_abs_384) : "f"(gv[7]));
                q_amax_3 = max_noftz(q_amax_3, _abs_384);
                float _abs_385;
                asm("abs.f32 %0, %1;" : "=f"(_abs_385) : "f"(gv[8]));
                q_amax_3 = max_noftz(q_amax_3, _abs_385);
                float _abs_386;
                asm("abs.f32 %0, %1;" : "=f"(_abs_386) : "f"(gv[9]));
                q_amax_3 = max_noftz(q_amax_3, _abs_386);
                float _abs_387;
                asm("abs.f32 %0, %1;" : "=f"(_abs_387) : "f"(gv[10]));
                q_amax_3 = max_noftz(q_amax_3, _abs_387);
                float _abs_388;
                asm("abs.f32 %0, %1;" : "=f"(_abs_388) : "f"(gv[11]));
                q_amax_3 = max_noftz(q_amax_3, _abs_388);
                float _abs_389;
                asm("abs.f32 %0, %1;" : "=f"(_abs_389) : "f"(gv[12]));
                q_amax_3 = max_noftz(q_amax_3, _abs_389);
                float _abs_390;
                asm("abs.f32 %0, %1;" : "=f"(_abs_390) : "f"(gv[13]));
                q_amax_3 = max_noftz(q_amax_3, _abs_390);
                float _abs_391;
                asm("abs.f32 %0, %1;" : "=f"(_abs_391) : "f"(gv[14]));
                q_amax_3 = max_noftz(q_amax_3, _abs_391);
                float _abs_392;
                asm("abs.f32 %0, %1;" : "=f"(_abs_392) : "f"(gv[15]));
                q_amax_3 = max_noftz(q_amax_3, _abs_392);
                float q_v_3 = __fdiv_rn(q_amax_3, q_den);
                uint16_t q_sf_pair_3;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_3) : "f"(0.0f), "f"(q_v_3));
                unsigned int q_sf_byte_3 = (unsigned int)q_sf_pair_3 & 255;
                uint16_t _e4m3x2_decode_394 = (uint16_t)(q_sf_byte_3 & 0xFFu);
                uint32_t _f16x2_decode_394;
                float _fp8_e4m3_decode_393;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_394) : "h"(_e4m3x2_decode_394));
                uint16_t _f16_decode_394 = (uint16_t)_f16x2_decode_394;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_393) : "h"(_f16_decode_394));
                float q_scale_3;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_3) : "f"(_fp8_e4m3_decode_393), "f"(q_g));
                float _fdiv_395 = __fdiv_rn(1.0f, q_scale_3);
                float q_rcp_3 = ((q_sf_byte_3 != 0) ? _fdiv_395 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_3);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_3);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_3);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_3);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_3);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_3);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_3);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_3);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_3);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_3);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_3);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_3);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_3);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_3);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_3);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_3);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[2] = block_codes[0];
                codes[3] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 2 + 1)) + (0)) = (unsigned char)(q_sf_byte_3);
                }
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.b32 [%0], {%1, %2, %3, %4}; }" :: "l"(packed + (row * 2176 + f_tile_5 * 16 + 4)), "r"(codes[(0) + 0]), "r"(codes[(0) + 1]), "r"(codes[(0) + 2]), "r"(codes[(0) + 3]), "r"((unsigned int)(row < M)) : "memory");
                bw[0] = gw[32];
                bw[1] = gw[33];
                bw[2] = gw[34];
                bw[3] = gw[35];
                bw[4] = gw[36];
                bw[5] = gw[37];
                bw[6] = gw[38];
                bw[7] = gw[39];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[32];
                bw[1] = uw[33];
                bw[2] = uw[34];
                bw[3] = uw[35];
                bw[4] = uw[36];
                bw[5] = uw[37];
                bw[6] = uw[38];
                bw[7] = uw[39];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_397;
                asm("neg.f32 %0, %1;" : "=f"(_neg_397) : "f"(gv[0]));
                float _exp_396 = expf(_neg_397);
                float den_64;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_64) : "f"(_exp_396), "f"(1.0f));
                float _fdiv_398 = __fdiv_rn(1.0f, den_64);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_398);
                float _neg_400;
                asm("neg.f32 %0, %1;" : "=f"(_neg_400) : "f"(gv[1]));
                float _exp_399 = expf(_neg_400);
                float den_65;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_65) : "f"(_exp_399), "f"(1.0f));
                float _fdiv_401 = __fdiv_rn(1.0f, den_65);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_401);
                float _neg_403;
                asm("neg.f32 %0, %1;" : "=f"(_neg_403) : "f"(gv[2]));
                float _exp_402 = expf(_neg_403);
                float den_66;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_66) : "f"(_exp_402), "f"(1.0f));
                float _fdiv_404 = __fdiv_rn(1.0f, den_66);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_404);
                float _neg_406;
                asm("neg.f32 %0, %1;" : "=f"(_neg_406) : "f"(gv[3]));
                float _exp_405 = expf(_neg_406);
                float den_67;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_67) : "f"(_exp_405), "f"(1.0f));
                float _fdiv_407 = __fdiv_rn(1.0f, den_67);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_407);
                float _neg_409;
                asm("neg.f32 %0, %1;" : "=f"(_neg_409) : "f"(gv[4]));
                float _exp_408 = expf(_neg_409);
                float den_68;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_68) : "f"(_exp_408), "f"(1.0f));
                float _fdiv_410 = __fdiv_rn(1.0f, den_68);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_410);
                float _neg_412;
                asm("neg.f32 %0, %1;" : "=f"(_neg_412) : "f"(gv[5]));
                float _exp_411 = expf(_neg_412);
                float den_69;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_69) : "f"(_exp_411), "f"(1.0f));
                float _fdiv_413 = __fdiv_rn(1.0f, den_69);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_413);
                float _neg_415;
                asm("neg.f32 %0, %1;" : "=f"(_neg_415) : "f"(gv[6]));
                float _exp_414 = expf(_neg_415);
                float den_70;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_70) : "f"(_exp_414), "f"(1.0f));
                float _fdiv_416 = __fdiv_rn(1.0f, den_70);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_416);
                float _neg_418;
                asm("neg.f32 %0, %1;" : "=f"(_neg_418) : "f"(gv[7]));
                float _exp_417 = expf(_neg_418);
                float den_71;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_71) : "f"(_exp_417), "f"(1.0f));
                float _fdiv_419 = __fdiv_rn(1.0f, den_71);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_419);
                float _neg_421;
                asm("neg.f32 %0, %1;" : "=f"(_neg_421) : "f"(gv[8]));
                float _exp_420 = expf(_neg_421);
                float den_72;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_72) : "f"(_exp_420), "f"(1.0f));
                float _fdiv_422 = __fdiv_rn(1.0f, den_72);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_422);
                float _neg_424;
                asm("neg.f32 %0, %1;" : "=f"(_neg_424) : "f"(gv[9]));
                float _exp_423 = expf(_neg_424);
                float den_73;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_73) : "f"(_exp_423), "f"(1.0f));
                float _fdiv_425 = __fdiv_rn(1.0f, den_73);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_425);
                float _neg_427;
                asm("neg.f32 %0, %1;" : "=f"(_neg_427) : "f"(gv[10]));
                float _exp_426 = expf(_neg_427);
                float den_74;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_74) : "f"(_exp_426), "f"(1.0f));
                float _fdiv_428 = __fdiv_rn(1.0f, den_74);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_428);
                float _neg_430;
                asm("neg.f32 %0, %1;" : "=f"(_neg_430) : "f"(gv[11]));
                float _exp_429 = expf(_neg_430);
                float den_75;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_75) : "f"(_exp_429), "f"(1.0f));
                float _fdiv_431 = __fdiv_rn(1.0f, den_75);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_431);
                float _neg_433;
                asm("neg.f32 %0, %1;" : "=f"(_neg_433) : "f"(gv[12]));
                float _exp_432 = expf(_neg_433);
                float den_76;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_76) : "f"(_exp_432), "f"(1.0f));
                float _fdiv_434 = __fdiv_rn(1.0f, den_76);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_434);
                float _neg_436;
                asm("neg.f32 %0, %1;" : "=f"(_neg_436) : "f"(gv[13]));
                float _exp_435 = expf(_neg_436);
                float den_77;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_77) : "f"(_exp_435), "f"(1.0f));
                float _fdiv_437 = __fdiv_rn(1.0f, den_77);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_437);
                float _neg_439;
                asm("neg.f32 %0, %1;" : "=f"(_neg_439) : "f"(gv[14]));
                float _exp_438 = expf(_neg_439);
                float den_78;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_78) : "f"(_exp_438), "f"(1.0f));
                float _fdiv_440 = __fdiv_rn(1.0f, den_78);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_440);
                float _neg_442;
                asm("neg.f32 %0, %1;" : "=f"(_neg_442) : "f"(gv[15]));
                float _exp_441 = expf(_neg_442);
                float den_79;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_79) : "f"(_exp_441), "f"(1.0f));
                float _fdiv_443 = __fdiv_rn(1.0f, den_79);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_443);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_4 = 0.0f;
                float _abs_444;
                asm("abs.f32 %0, %1;" : "=f"(_abs_444) : "f"(gv[0]));
                q_amax_4 = max_noftz(q_amax_4, _abs_444);
                float _abs_445;
                asm("abs.f32 %0, %1;" : "=f"(_abs_445) : "f"(gv[1]));
                q_amax_4 = max_noftz(q_amax_4, _abs_445);
                float _abs_446;
                asm("abs.f32 %0, %1;" : "=f"(_abs_446) : "f"(gv[2]));
                q_amax_4 = max_noftz(q_amax_4, _abs_446);
                float _abs_447;
                asm("abs.f32 %0, %1;" : "=f"(_abs_447) : "f"(gv[3]));
                q_amax_4 = max_noftz(q_amax_4, _abs_447);
                float _abs_448;
                asm("abs.f32 %0, %1;" : "=f"(_abs_448) : "f"(gv[4]));
                q_amax_4 = max_noftz(q_amax_4, _abs_448);
                float _abs_449;
                asm("abs.f32 %0, %1;" : "=f"(_abs_449) : "f"(gv[5]));
                q_amax_4 = max_noftz(q_amax_4, _abs_449);
                float _abs_450;
                asm("abs.f32 %0, %1;" : "=f"(_abs_450) : "f"(gv[6]));
                q_amax_4 = max_noftz(q_amax_4, _abs_450);
                float _abs_451;
                asm("abs.f32 %0, %1;" : "=f"(_abs_451) : "f"(gv[7]));
                q_amax_4 = max_noftz(q_amax_4, _abs_451);
                float _abs_452;
                asm("abs.f32 %0, %1;" : "=f"(_abs_452) : "f"(gv[8]));
                q_amax_4 = max_noftz(q_amax_4, _abs_452);
                float _abs_453;
                asm("abs.f32 %0, %1;" : "=f"(_abs_453) : "f"(gv[9]));
                q_amax_4 = max_noftz(q_amax_4, _abs_453);
                float _abs_454;
                asm("abs.f32 %0, %1;" : "=f"(_abs_454) : "f"(gv[10]));
                q_amax_4 = max_noftz(q_amax_4, _abs_454);
                float _abs_455;
                asm("abs.f32 %0, %1;" : "=f"(_abs_455) : "f"(gv[11]));
                q_amax_4 = max_noftz(q_amax_4, _abs_455);
                float _abs_456;
                asm("abs.f32 %0, %1;" : "=f"(_abs_456) : "f"(gv[12]));
                q_amax_4 = max_noftz(q_amax_4, _abs_456);
                float _abs_457;
                asm("abs.f32 %0, %1;" : "=f"(_abs_457) : "f"(gv[13]));
                q_amax_4 = max_noftz(q_amax_4, _abs_457);
                float _abs_458;
                asm("abs.f32 %0, %1;" : "=f"(_abs_458) : "f"(gv[14]));
                q_amax_4 = max_noftz(q_amax_4, _abs_458);
                float _abs_459;
                asm("abs.f32 %0, %1;" : "=f"(_abs_459) : "f"(gv[15]));
                q_amax_4 = max_noftz(q_amax_4, _abs_459);
                float q_v_4 = __fdiv_rn(q_amax_4, q_den);
                uint16_t q_sf_pair_4;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_4) : "f"(0.0f), "f"(q_v_4));
                unsigned int q_sf_byte_4 = (unsigned int)q_sf_pair_4 & 255;
                uint16_t _e4m3x2_decode_461 = (uint16_t)(q_sf_byte_4 & 0xFFu);
                uint32_t _f16x2_decode_461;
                float _fp8_e4m3_decode_460;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_461) : "h"(_e4m3x2_decode_461));
                uint16_t _f16_decode_461 = (uint16_t)_f16x2_decode_461;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_460) : "h"(_f16_decode_461));
                float q_scale_4;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_4) : "f"(_fp8_e4m3_decode_460), "f"(q_g));
                float _fdiv_462 = __fdiv_rn(1.0f, q_scale_4);
                float q_rcp_4 = ((q_sf_byte_4 != 0) ? _fdiv_462 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_4);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_4);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_4);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_4);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_4);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_4);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_4);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_4);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_4);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_4);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_4);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_4);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_4);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_4);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_4);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_4);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[0] = block_codes[0];
                codes[1] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 4)) + (0)) = (unsigned char)(q_sf_byte_4);
                }
                bw[0] = gw[40];
                bw[1] = gw[41];
                bw[2] = gw[42];
                bw[3] = gw[43];
                bw[4] = gw[44];
                bw[5] = gw[45];
                bw[6] = gw[46];
                bw[7] = gw[47];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[40];
                bw[1] = uw[41];
                bw[2] = uw[42];
                bw[3] = uw[43];
                bw[4] = uw[44];
                bw[5] = uw[45];
                bw[6] = uw[46];
                bw[7] = uw[47];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_464;
                asm("neg.f32 %0, %1;" : "=f"(_neg_464) : "f"(gv[0]));
                float _exp_463 = expf(_neg_464);
                float den_80;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_80) : "f"(_exp_463), "f"(1.0f));
                float _fdiv_465 = __fdiv_rn(1.0f, den_80);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_465);
                float _neg_467;
                asm("neg.f32 %0, %1;" : "=f"(_neg_467) : "f"(gv[1]));
                float _exp_466 = expf(_neg_467);
                float den_81;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_81) : "f"(_exp_466), "f"(1.0f));
                float _fdiv_468 = __fdiv_rn(1.0f, den_81);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_468);
                float _neg_470;
                asm("neg.f32 %0, %1;" : "=f"(_neg_470) : "f"(gv[2]));
                float _exp_469 = expf(_neg_470);
                float den_82;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_82) : "f"(_exp_469), "f"(1.0f));
                float _fdiv_471 = __fdiv_rn(1.0f, den_82);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_471);
                float _neg_473;
                asm("neg.f32 %0, %1;" : "=f"(_neg_473) : "f"(gv[3]));
                float _exp_472 = expf(_neg_473);
                float den_83;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_83) : "f"(_exp_472), "f"(1.0f));
                float _fdiv_474 = __fdiv_rn(1.0f, den_83);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_474);
                float _neg_476;
                asm("neg.f32 %0, %1;" : "=f"(_neg_476) : "f"(gv[4]));
                float _exp_475 = expf(_neg_476);
                float den_84;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_84) : "f"(_exp_475), "f"(1.0f));
                float _fdiv_477 = __fdiv_rn(1.0f, den_84);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_477);
                float _neg_479;
                asm("neg.f32 %0, %1;" : "=f"(_neg_479) : "f"(gv[5]));
                float _exp_478 = expf(_neg_479);
                float den_85;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_85) : "f"(_exp_478), "f"(1.0f));
                float _fdiv_480 = __fdiv_rn(1.0f, den_85);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_480);
                float _neg_482;
                asm("neg.f32 %0, %1;" : "=f"(_neg_482) : "f"(gv[6]));
                float _exp_481 = expf(_neg_482);
                float den_86;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_86) : "f"(_exp_481), "f"(1.0f));
                float _fdiv_483 = __fdiv_rn(1.0f, den_86);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_483);
                float _neg_485;
                asm("neg.f32 %0, %1;" : "=f"(_neg_485) : "f"(gv[7]));
                float _exp_484 = expf(_neg_485);
                float den_87;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_87) : "f"(_exp_484), "f"(1.0f));
                float _fdiv_486 = __fdiv_rn(1.0f, den_87);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_486);
                float _neg_488;
                asm("neg.f32 %0, %1;" : "=f"(_neg_488) : "f"(gv[8]));
                float _exp_487 = expf(_neg_488);
                float den_88;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_88) : "f"(_exp_487), "f"(1.0f));
                float _fdiv_489 = __fdiv_rn(1.0f, den_88);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_489);
                float _neg_491;
                asm("neg.f32 %0, %1;" : "=f"(_neg_491) : "f"(gv[9]));
                float _exp_490 = expf(_neg_491);
                float den_89;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_89) : "f"(_exp_490), "f"(1.0f));
                float _fdiv_492 = __fdiv_rn(1.0f, den_89);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_492);
                float _neg_494;
                asm("neg.f32 %0, %1;" : "=f"(_neg_494) : "f"(gv[10]));
                float _exp_493 = expf(_neg_494);
                float den_90;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_90) : "f"(_exp_493), "f"(1.0f));
                float _fdiv_495 = __fdiv_rn(1.0f, den_90);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_495);
                float _neg_497;
                asm("neg.f32 %0, %1;" : "=f"(_neg_497) : "f"(gv[11]));
                float _exp_496 = expf(_neg_497);
                float den_91;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_91) : "f"(_exp_496), "f"(1.0f));
                float _fdiv_498 = __fdiv_rn(1.0f, den_91);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_498);
                float _neg_500;
                asm("neg.f32 %0, %1;" : "=f"(_neg_500) : "f"(gv[12]));
                float _exp_499 = expf(_neg_500);
                float den_92;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_92) : "f"(_exp_499), "f"(1.0f));
                float _fdiv_501 = __fdiv_rn(1.0f, den_92);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_501);
                float _neg_503;
                asm("neg.f32 %0, %1;" : "=f"(_neg_503) : "f"(gv[13]));
                float _exp_502 = expf(_neg_503);
                float den_93;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_93) : "f"(_exp_502), "f"(1.0f));
                float _fdiv_504 = __fdiv_rn(1.0f, den_93);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_504);
                float _neg_506;
                asm("neg.f32 %0, %1;" : "=f"(_neg_506) : "f"(gv[14]));
                float _exp_505 = expf(_neg_506);
                float den_94;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_94) : "f"(_exp_505), "f"(1.0f));
                float _fdiv_507 = __fdiv_rn(1.0f, den_94);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_507);
                float _neg_509;
                asm("neg.f32 %0, %1;" : "=f"(_neg_509) : "f"(gv[15]));
                float _exp_508 = expf(_neg_509);
                float den_95;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_95) : "f"(_exp_508), "f"(1.0f));
                float _fdiv_510 = __fdiv_rn(1.0f, den_95);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_510);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_5 = 0.0f;
                float _abs_511;
                asm("abs.f32 %0, %1;" : "=f"(_abs_511) : "f"(gv[0]));
                q_amax_5 = max_noftz(q_amax_5, _abs_511);
                float _abs_512;
                asm("abs.f32 %0, %1;" : "=f"(_abs_512) : "f"(gv[1]));
                q_amax_5 = max_noftz(q_amax_5, _abs_512);
                float _abs_513;
                asm("abs.f32 %0, %1;" : "=f"(_abs_513) : "f"(gv[2]));
                q_amax_5 = max_noftz(q_amax_5, _abs_513);
                float _abs_514;
                asm("abs.f32 %0, %1;" : "=f"(_abs_514) : "f"(gv[3]));
                q_amax_5 = max_noftz(q_amax_5, _abs_514);
                float _abs_515;
                asm("abs.f32 %0, %1;" : "=f"(_abs_515) : "f"(gv[4]));
                q_amax_5 = max_noftz(q_amax_5, _abs_515);
                float _abs_516;
                asm("abs.f32 %0, %1;" : "=f"(_abs_516) : "f"(gv[5]));
                q_amax_5 = max_noftz(q_amax_5, _abs_516);
                float _abs_517;
                asm("abs.f32 %0, %1;" : "=f"(_abs_517) : "f"(gv[6]));
                q_amax_5 = max_noftz(q_amax_5, _abs_517);
                float _abs_518;
                asm("abs.f32 %0, %1;" : "=f"(_abs_518) : "f"(gv[7]));
                q_amax_5 = max_noftz(q_amax_5, _abs_518);
                float _abs_519;
                asm("abs.f32 %0, %1;" : "=f"(_abs_519) : "f"(gv[8]));
                q_amax_5 = max_noftz(q_amax_5, _abs_519);
                float _abs_520;
                asm("abs.f32 %0, %1;" : "=f"(_abs_520) : "f"(gv[9]));
                q_amax_5 = max_noftz(q_amax_5, _abs_520);
                float _abs_521;
                asm("abs.f32 %0, %1;" : "=f"(_abs_521) : "f"(gv[10]));
                q_amax_5 = max_noftz(q_amax_5, _abs_521);
                float _abs_522;
                asm("abs.f32 %0, %1;" : "=f"(_abs_522) : "f"(gv[11]));
                q_amax_5 = max_noftz(q_amax_5, _abs_522);
                float _abs_523;
                asm("abs.f32 %0, %1;" : "=f"(_abs_523) : "f"(gv[12]));
                q_amax_5 = max_noftz(q_amax_5, _abs_523);
                float _abs_524;
                asm("abs.f32 %0, %1;" : "=f"(_abs_524) : "f"(gv[13]));
                q_amax_5 = max_noftz(q_amax_5, _abs_524);
                float _abs_525;
                asm("abs.f32 %0, %1;" : "=f"(_abs_525) : "f"(gv[14]));
                q_amax_5 = max_noftz(q_amax_5, _abs_525);
                float _abs_526;
                asm("abs.f32 %0, %1;" : "=f"(_abs_526) : "f"(gv[15]));
                q_amax_5 = max_noftz(q_amax_5, _abs_526);
                float q_v_5 = __fdiv_rn(q_amax_5, q_den);
                uint16_t q_sf_pair_5;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_5) : "f"(0.0f), "f"(q_v_5));
                unsigned int q_sf_byte_5 = (unsigned int)q_sf_pair_5 & 255;
                uint16_t _e4m3x2_decode_528 = (uint16_t)(q_sf_byte_5 & 0xFFu);
                uint32_t _f16x2_decode_528;
                float _fp8_e4m3_decode_527;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_528) : "h"(_e4m3x2_decode_528));
                uint16_t _f16_decode_528 = (uint16_t)_f16x2_decode_528;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_527) : "h"(_f16_decode_528));
                float q_scale_5;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_5) : "f"(_fp8_e4m3_decode_527), "f"(q_g));
                float _fdiv_529 = __fdiv_rn(1.0f, q_scale_5);
                float q_rcp_5 = ((q_sf_byte_5 != 0) ? _fdiv_529 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_5);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_5);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_5);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_5);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_5);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_5);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_5);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_5);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_5);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_5);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_5);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_5);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_5);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_5);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_5);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_5);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[2] = block_codes[0];
                codes[3] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 4 + 1)) + (0)) = (unsigned char)(q_sf_byte_5);
                }
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.b32 [%0], {%1, %2, %3, %4}; }" :: "l"(packed + (row * 2176 + f_tile_5 * 16 + 8)), "r"(codes[(0) + 0]), "r"(codes[(0) + 1]), "r"(codes[(0) + 2]), "r"(codes[(0) + 3]), "r"((unsigned int)(row < M)) : "memory");
                bw[0] = gw[48];
                bw[1] = gw[49];
                bw[2] = gw[50];
                bw[3] = gw[51];
                bw[4] = gw[52];
                bw[5] = gw[53];
                bw[6] = gw[54];
                bw[7] = gw[55];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[48];
                bw[1] = uw[49];
                bw[2] = uw[50];
                bw[3] = uw[51];
                bw[4] = uw[52];
                bw[5] = uw[53];
                bw[6] = uw[54];
                bw[7] = uw[55];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_531;
                asm("neg.f32 %0, %1;" : "=f"(_neg_531) : "f"(gv[0]));
                float _exp_530 = expf(_neg_531);
                float den_96;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_96) : "f"(_exp_530), "f"(1.0f));
                float _fdiv_532 = __fdiv_rn(1.0f, den_96);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_532);
                float _neg_534;
                asm("neg.f32 %0, %1;" : "=f"(_neg_534) : "f"(gv[1]));
                float _exp_533 = expf(_neg_534);
                float den_97;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_97) : "f"(_exp_533), "f"(1.0f));
                float _fdiv_535 = __fdiv_rn(1.0f, den_97);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_535);
                float _neg_537;
                asm("neg.f32 %0, %1;" : "=f"(_neg_537) : "f"(gv[2]));
                float _exp_536 = expf(_neg_537);
                float den_98;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_98) : "f"(_exp_536), "f"(1.0f));
                float _fdiv_538 = __fdiv_rn(1.0f, den_98);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_538);
                float _neg_540;
                asm("neg.f32 %0, %1;" : "=f"(_neg_540) : "f"(gv[3]));
                float _exp_539 = expf(_neg_540);
                float den_99;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_99) : "f"(_exp_539), "f"(1.0f));
                float _fdiv_541 = __fdiv_rn(1.0f, den_99);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_541);
                float _neg_543;
                asm("neg.f32 %0, %1;" : "=f"(_neg_543) : "f"(gv[4]));
                float _exp_542 = expf(_neg_543);
                float den_100;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_100) : "f"(_exp_542), "f"(1.0f));
                float _fdiv_544 = __fdiv_rn(1.0f, den_100);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_544);
                float _neg_546;
                asm("neg.f32 %0, %1;" : "=f"(_neg_546) : "f"(gv[5]));
                float _exp_545 = expf(_neg_546);
                float den_101;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_101) : "f"(_exp_545), "f"(1.0f));
                float _fdiv_547 = __fdiv_rn(1.0f, den_101);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_547);
                float _neg_549;
                asm("neg.f32 %0, %1;" : "=f"(_neg_549) : "f"(gv[6]));
                float _exp_548 = expf(_neg_549);
                float den_102;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_102) : "f"(_exp_548), "f"(1.0f));
                float _fdiv_550 = __fdiv_rn(1.0f, den_102);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_550);
                float _neg_552;
                asm("neg.f32 %0, %1;" : "=f"(_neg_552) : "f"(gv[7]));
                float _exp_551 = expf(_neg_552);
                float den_103;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_103) : "f"(_exp_551), "f"(1.0f));
                float _fdiv_553 = __fdiv_rn(1.0f, den_103);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_553);
                float _neg_555;
                asm("neg.f32 %0, %1;" : "=f"(_neg_555) : "f"(gv[8]));
                float _exp_554 = expf(_neg_555);
                float den_104;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_104) : "f"(_exp_554), "f"(1.0f));
                float _fdiv_556 = __fdiv_rn(1.0f, den_104);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_556);
                float _neg_558;
                asm("neg.f32 %0, %1;" : "=f"(_neg_558) : "f"(gv[9]));
                float _exp_557 = expf(_neg_558);
                float den_105;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_105) : "f"(_exp_557), "f"(1.0f));
                float _fdiv_559 = __fdiv_rn(1.0f, den_105);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_559);
                float _neg_561;
                asm("neg.f32 %0, %1;" : "=f"(_neg_561) : "f"(gv[10]));
                float _exp_560 = expf(_neg_561);
                float den_106;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_106) : "f"(_exp_560), "f"(1.0f));
                float _fdiv_562 = __fdiv_rn(1.0f, den_106);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_562);
                float _neg_564;
                asm("neg.f32 %0, %1;" : "=f"(_neg_564) : "f"(gv[11]));
                float _exp_563 = expf(_neg_564);
                float den_107;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_107) : "f"(_exp_563), "f"(1.0f));
                float _fdiv_565 = __fdiv_rn(1.0f, den_107);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_565);
                float _neg_567;
                asm("neg.f32 %0, %1;" : "=f"(_neg_567) : "f"(gv[12]));
                float _exp_566 = expf(_neg_567);
                float den_108;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_108) : "f"(_exp_566), "f"(1.0f));
                float _fdiv_568 = __fdiv_rn(1.0f, den_108);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_568);
                float _neg_570;
                asm("neg.f32 %0, %1;" : "=f"(_neg_570) : "f"(gv[13]));
                float _exp_569 = expf(_neg_570);
                float den_109;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_109) : "f"(_exp_569), "f"(1.0f));
                float _fdiv_571 = __fdiv_rn(1.0f, den_109);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_571);
                float _neg_573;
                asm("neg.f32 %0, %1;" : "=f"(_neg_573) : "f"(gv[14]));
                float _exp_572 = expf(_neg_573);
                float den_110;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_110) : "f"(_exp_572), "f"(1.0f));
                float _fdiv_574 = __fdiv_rn(1.0f, den_110);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_574);
                float _neg_576;
                asm("neg.f32 %0, %1;" : "=f"(_neg_576) : "f"(gv[15]));
                float _exp_575 = expf(_neg_576);
                float den_111;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_111) : "f"(_exp_575), "f"(1.0f));
                float _fdiv_577 = __fdiv_rn(1.0f, den_111);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_577);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_6 = 0.0f;
                float _abs_578;
                asm("abs.f32 %0, %1;" : "=f"(_abs_578) : "f"(gv[0]));
                q_amax_6 = max_noftz(q_amax_6, _abs_578);
                float _abs_579;
                asm("abs.f32 %0, %1;" : "=f"(_abs_579) : "f"(gv[1]));
                q_amax_6 = max_noftz(q_amax_6, _abs_579);
                float _abs_580;
                asm("abs.f32 %0, %1;" : "=f"(_abs_580) : "f"(gv[2]));
                q_amax_6 = max_noftz(q_amax_6, _abs_580);
                float _abs_581;
                asm("abs.f32 %0, %1;" : "=f"(_abs_581) : "f"(gv[3]));
                q_amax_6 = max_noftz(q_amax_6, _abs_581);
                float _abs_582;
                asm("abs.f32 %0, %1;" : "=f"(_abs_582) : "f"(gv[4]));
                q_amax_6 = max_noftz(q_amax_6, _abs_582);
                float _abs_583;
                asm("abs.f32 %0, %1;" : "=f"(_abs_583) : "f"(gv[5]));
                q_amax_6 = max_noftz(q_amax_6, _abs_583);
                float _abs_584;
                asm("abs.f32 %0, %1;" : "=f"(_abs_584) : "f"(gv[6]));
                q_amax_6 = max_noftz(q_amax_6, _abs_584);
                float _abs_585;
                asm("abs.f32 %0, %1;" : "=f"(_abs_585) : "f"(gv[7]));
                q_amax_6 = max_noftz(q_amax_6, _abs_585);
                float _abs_586;
                asm("abs.f32 %0, %1;" : "=f"(_abs_586) : "f"(gv[8]));
                q_amax_6 = max_noftz(q_amax_6, _abs_586);
                float _abs_587;
                asm("abs.f32 %0, %1;" : "=f"(_abs_587) : "f"(gv[9]));
                q_amax_6 = max_noftz(q_amax_6, _abs_587);
                float _abs_588;
                asm("abs.f32 %0, %1;" : "=f"(_abs_588) : "f"(gv[10]));
                q_amax_6 = max_noftz(q_amax_6, _abs_588);
                float _abs_589;
                asm("abs.f32 %0, %1;" : "=f"(_abs_589) : "f"(gv[11]));
                q_amax_6 = max_noftz(q_amax_6, _abs_589);
                float _abs_590;
                asm("abs.f32 %0, %1;" : "=f"(_abs_590) : "f"(gv[12]));
                q_amax_6 = max_noftz(q_amax_6, _abs_590);
                float _abs_591;
                asm("abs.f32 %0, %1;" : "=f"(_abs_591) : "f"(gv[13]));
                q_amax_6 = max_noftz(q_amax_6, _abs_591);
                float _abs_592;
                asm("abs.f32 %0, %1;" : "=f"(_abs_592) : "f"(gv[14]));
                q_amax_6 = max_noftz(q_amax_6, _abs_592);
                float _abs_593;
                asm("abs.f32 %0, %1;" : "=f"(_abs_593) : "f"(gv[15]));
                q_amax_6 = max_noftz(q_amax_6, _abs_593);
                float q_v_6 = __fdiv_rn(q_amax_6, q_den);
                uint16_t q_sf_pair_6;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_6) : "f"(0.0f), "f"(q_v_6));
                unsigned int q_sf_byte_6 = (unsigned int)q_sf_pair_6 & 255;
                uint16_t _e4m3x2_decode_595 = (uint16_t)(q_sf_byte_6 & 0xFFu);
                uint32_t _f16x2_decode_595;
                float _fp8_e4m3_decode_594;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_595) : "h"(_e4m3x2_decode_595));
                uint16_t _f16_decode_595 = (uint16_t)_f16x2_decode_595;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_594) : "h"(_f16_decode_595));
                float q_scale_6;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_6) : "f"(_fp8_e4m3_decode_594), "f"(q_g));
                float _fdiv_596 = __fdiv_rn(1.0f, q_scale_6);
                float q_rcp_6 = ((q_sf_byte_6 != 0) ? _fdiv_596 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_6);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_6);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_6);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_6);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_6);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_6);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_6);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_6);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_6);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_6);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_6);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_6);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_6);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_6);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_6);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_6);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[0] = block_codes[0];
                codes[1] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 6)) + (0)) = (unsigned char)(q_sf_byte_6);
                }
                bw[0] = gw[56];
                bw[1] = gw[57];
                bw[2] = gw[58];
                bw[3] = gw[59];
                bw[4] = gw[60];
                bw[5] = gw[61];
                bw[6] = gw[62];
                bw[7] = gw[63];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                bw[0] = uw[56];
                bw[1] = uw[57];
                bw[2] = uw[58];
                bw[3] = uw[59];
                bw[4] = uw[60];
                bw[5] = uw[61];
                bw[6] = uw[62];
                bw[7] = uw[63];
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&uv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float _neg_598;
                asm("neg.f32 %0, %1;" : "=f"(_neg_598) : "f"(gv[0]));
                float _exp_597 = expf(_neg_598);
                float den_112;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_112) : "f"(_exp_597), "f"(1.0f));
                float _fdiv_599 = __fdiv_rn(1.0f, den_112);
                gv[0] = mul_f32_rn_noftz(gv[0], _fdiv_599);
                float _neg_601;
                asm("neg.f32 %0, %1;" : "=f"(_neg_601) : "f"(gv[1]));
                float _exp_600 = expf(_neg_601);
                float den_113;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_113) : "f"(_exp_600), "f"(1.0f));
                float _fdiv_602 = __fdiv_rn(1.0f, den_113);
                gv[1] = mul_f32_rn_noftz(gv[1], _fdiv_602);
                float _neg_604;
                asm("neg.f32 %0, %1;" : "=f"(_neg_604) : "f"(gv[2]));
                float _exp_603 = expf(_neg_604);
                float den_114;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_114) : "f"(_exp_603), "f"(1.0f));
                float _fdiv_605 = __fdiv_rn(1.0f, den_114);
                gv[2] = mul_f32_rn_noftz(gv[2], _fdiv_605);
                float _neg_607;
                asm("neg.f32 %0, %1;" : "=f"(_neg_607) : "f"(gv[3]));
                float _exp_606 = expf(_neg_607);
                float den_115;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_115) : "f"(_exp_606), "f"(1.0f));
                float _fdiv_608 = __fdiv_rn(1.0f, den_115);
                gv[3] = mul_f32_rn_noftz(gv[3], _fdiv_608);
                float _neg_610;
                asm("neg.f32 %0, %1;" : "=f"(_neg_610) : "f"(gv[4]));
                float _exp_609 = expf(_neg_610);
                float den_116;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_116) : "f"(_exp_609), "f"(1.0f));
                float _fdiv_611 = __fdiv_rn(1.0f, den_116);
                gv[4] = mul_f32_rn_noftz(gv[4], _fdiv_611);
                float _neg_613;
                asm("neg.f32 %0, %1;" : "=f"(_neg_613) : "f"(gv[5]));
                float _exp_612 = expf(_neg_613);
                float den_117;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_117) : "f"(_exp_612), "f"(1.0f));
                float _fdiv_614 = __fdiv_rn(1.0f, den_117);
                gv[5] = mul_f32_rn_noftz(gv[5], _fdiv_614);
                float _neg_616;
                asm("neg.f32 %0, %1;" : "=f"(_neg_616) : "f"(gv[6]));
                float _exp_615 = expf(_neg_616);
                float den_118;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_118) : "f"(_exp_615), "f"(1.0f));
                float _fdiv_617 = __fdiv_rn(1.0f, den_118);
                gv[6] = mul_f32_rn_noftz(gv[6], _fdiv_617);
                float _neg_619;
                asm("neg.f32 %0, %1;" : "=f"(_neg_619) : "f"(gv[7]));
                float _exp_618 = expf(_neg_619);
                float den_119;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_119) : "f"(_exp_618), "f"(1.0f));
                float _fdiv_620 = __fdiv_rn(1.0f, den_119);
                gv[7] = mul_f32_rn_noftz(gv[7], _fdiv_620);
                float _neg_622;
                asm("neg.f32 %0, %1;" : "=f"(_neg_622) : "f"(gv[8]));
                float _exp_621 = expf(_neg_622);
                float den_120;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_120) : "f"(_exp_621), "f"(1.0f));
                float _fdiv_623 = __fdiv_rn(1.0f, den_120);
                gv[8] = mul_f32_rn_noftz(gv[8], _fdiv_623);
                float _neg_625;
                asm("neg.f32 %0, %1;" : "=f"(_neg_625) : "f"(gv[9]));
                float _exp_624 = expf(_neg_625);
                float den_121;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_121) : "f"(_exp_624), "f"(1.0f));
                float _fdiv_626 = __fdiv_rn(1.0f, den_121);
                gv[9] = mul_f32_rn_noftz(gv[9], _fdiv_626);
                float _neg_628;
                asm("neg.f32 %0, %1;" : "=f"(_neg_628) : "f"(gv[10]));
                float _exp_627 = expf(_neg_628);
                float den_122;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_122) : "f"(_exp_627), "f"(1.0f));
                float _fdiv_629 = __fdiv_rn(1.0f, den_122);
                gv[10] = mul_f32_rn_noftz(gv[10], _fdiv_629);
                float _neg_631;
                asm("neg.f32 %0, %1;" : "=f"(_neg_631) : "f"(gv[11]));
                float _exp_630 = expf(_neg_631);
                float den_123;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_123) : "f"(_exp_630), "f"(1.0f));
                float _fdiv_632 = __fdiv_rn(1.0f, den_123);
                gv[11] = mul_f32_rn_noftz(gv[11], _fdiv_632);
                float _neg_634;
                asm("neg.f32 %0, %1;" : "=f"(_neg_634) : "f"(gv[12]));
                float _exp_633 = expf(_neg_634);
                float den_124;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_124) : "f"(_exp_633), "f"(1.0f));
                float _fdiv_635 = __fdiv_rn(1.0f, den_124);
                gv[12] = mul_f32_rn_noftz(gv[12], _fdiv_635);
                float _neg_637;
                asm("neg.f32 %0, %1;" : "=f"(_neg_637) : "f"(gv[13]));
                float _exp_636 = expf(_neg_637);
                float den_125;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_125) : "f"(_exp_636), "f"(1.0f));
                float _fdiv_638 = __fdiv_rn(1.0f, den_125);
                gv[13] = mul_f32_rn_noftz(gv[13], _fdiv_638);
                float _neg_640;
                asm("neg.f32 %0, %1;" : "=f"(_neg_640) : "f"(gv[14]));
                float _exp_639 = expf(_neg_640);
                float den_126;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_126) : "f"(_exp_639), "f"(1.0f));
                float _fdiv_641 = __fdiv_rn(1.0f, den_126);
                gv[14] = mul_f32_rn_noftz(gv[14], _fdiv_641);
                float _neg_643;
                asm("neg.f32 %0, %1;" : "=f"(_neg_643) : "f"(gv[15]));
                float _exp_642 = expf(_neg_643);
                float den_127;
                asm("add.rn.f32 %0, %1, %2;" : "=f"(den_127) : "f"(_exp_642), "f"(1.0f));
                float _fdiv_644 = __fdiv_rn(1.0f, den_127);
                gv[15] = mul_f32_rn_noftz(gv[15], _fdiv_644);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                gv[0] = mul_f32_rn_noftz(gv[0], uv[0]);
                gv[1] = mul_f32_rn_noftz(gv[1], uv[1]);
                gv[2] = mul_f32_rn_noftz(gv[2], uv[2]);
                gv[3] = mul_f32_rn_noftz(gv[3], uv[3]);
                gv[4] = mul_f32_rn_noftz(gv[4], uv[4]);
                gv[5] = mul_f32_rn_noftz(gv[5], uv[5]);
                gv[6] = mul_f32_rn_noftz(gv[6], uv[6]);
                gv[7] = mul_f32_rn_noftz(gv[7], uv[7]);
                gv[8] = mul_f32_rn_noftz(gv[8], uv[8]);
                gv[9] = mul_f32_rn_noftz(gv[9], uv[9]);
                gv[10] = mul_f32_rn_noftz(gv[10], uv[10]);
                gv[11] = mul_f32_rn_noftz(gv[11], uv[11]);
                gv[12] = mul_f32_rn_noftz(gv[12], uv[12]);
                gv[13] = mul_f32_rn_noftz(gv[13], uv[13]);
                gv[14] = mul_f32_rn_noftz(gv[14], uv[14]);
                gv[15] = mul_f32_rn_noftz(gv[15], uv[15]);
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __half2 _h2 = __float22half2_rn(make_float2(gv[_lp*2 + 0], gv[_lp*2+1 + 0]));
                    bw[_lp] = *(uint32_t*)&_h2;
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
                        : "=l"(*reinterpret_cast<unsigned long long*>(&gv[_pair * 2]))
                        : "r"(bw[_pair]));
                }
                float q_amax_7 = 0.0f;
                float _abs_645;
                asm("abs.f32 %0, %1;" : "=f"(_abs_645) : "f"(gv[0]));
                q_amax_7 = max_noftz(q_amax_7, _abs_645);
                float _abs_646;
                asm("abs.f32 %0, %1;" : "=f"(_abs_646) : "f"(gv[1]));
                q_amax_7 = max_noftz(q_amax_7, _abs_646);
                float _abs_647;
                asm("abs.f32 %0, %1;" : "=f"(_abs_647) : "f"(gv[2]));
                q_amax_7 = max_noftz(q_amax_7, _abs_647);
                float _abs_648;
                asm("abs.f32 %0, %1;" : "=f"(_abs_648) : "f"(gv[3]));
                q_amax_7 = max_noftz(q_amax_7, _abs_648);
                float _abs_649;
                asm("abs.f32 %0, %1;" : "=f"(_abs_649) : "f"(gv[4]));
                q_amax_7 = max_noftz(q_amax_7, _abs_649);
                float _abs_650;
                asm("abs.f32 %0, %1;" : "=f"(_abs_650) : "f"(gv[5]));
                q_amax_7 = max_noftz(q_amax_7, _abs_650);
                float _abs_651;
                asm("abs.f32 %0, %1;" : "=f"(_abs_651) : "f"(gv[6]));
                q_amax_7 = max_noftz(q_amax_7, _abs_651);
                float _abs_652;
                asm("abs.f32 %0, %1;" : "=f"(_abs_652) : "f"(gv[7]));
                q_amax_7 = max_noftz(q_amax_7, _abs_652);
                float _abs_653;
                asm("abs.f32 %0, %1;" : "=f"(_abs_653) : "f"(gv[8]));
                q_amax_7 = max_noftz(q_amax_7, _abs_653);
                float _abs_654;
                asm("abs.f32 %0, %1;" : "=f"(_abs_654) : "f"(gv[9]));
                q_amax_7 = max_noftz(q_amax_7, _abs_654);
                float _abs_655;
                asm("abs.f32 %0, %1;" : "=f"(_abs_655) : "f"(gv[10]));
                q_amax_7 = max_noftz(q_amax_7, _abs_655);
                float _abs_656;
                asm("abs.f32 %0, %1;" : "=f"(_abs_656) : "f"(gv[11]));
                q_amax_7 = max_noftz(q_amax_7, _abs_656);
                float _abs_657;
                asm("abs.f32 %0, %1;" : "=f"(_abs_657) : "f"(gv[12]));
                q_amax_7 = max_noftz(q_amax_7, _abs_657);
                float _abs_658;
                asm("abs.f32 %0, %1;" : "=f"(_abs_658) : "f"(gv[13]));
                q_amax_7 = max_noftz(q_amax_7, _abs_658);
                float _abs_659;
                asm("abs.f32 %0, %1;" : "=f"(_abs_659) : "f"(gv[14]));
                q_amax_7 = max_noftz(q_amax_7, _abs_659);
                float _abs_660;
                asm("abs.f32 %0, %1;" : "=f"(_abs_660) : "f"(gv[15]));
                q_amax_7 = max_noftz(q_amax_7, _abs_660);
                float q_v_7 = __fdiv_rn(q_amax_7, q_den);
                uint16_t q_sf_pair_7;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q_sf_pair_7) : "f"(0.0f), "f"(q_v_7));
                unsigned int q_sf_byte_7 = (unsigned int)q_sf_pair_7 & 255;
                uint16_t _e4m3x2_decode_662 = (uint16_t)(q_sf_byte_7 & 0xFFu);
                uint32_t _f16x2_decode_662;
                float _fp8_e4m3_decode_661;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(_f16x2_decode_662) : "h"(_e4m3x2_decode_662));
                uint16_t _f16_decode_662 = (uint16_t)_f16x2_decode_662;
                asm("cvt.f32.f16 %0, %1;" : "=f"(_fp8_e4m3_decode_661) : "h"(_f16_decode_662));
                float q_scale_7;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(q_scale_7) : "f"(_fp8_e4m3_decode_661), "f"(q_g));
                float _fdiv_663 = __fdiv_rn(1.0f, q_scale_7);
                float q_rcp_7 = ((q_sf_byte_7 != 0) ? _fdiv_663 : 0.0f);
                gv[0] = mul_f32_rn_noftz(gv[0], q_rcp_7);
                gv[1] = mul_f32_rn_noftz(gv[1], q_rcp_7);
                gv[2] = mul_f32_rn_noftz(gv[2], q_rcp_7);
                gv[3] = mul_f32_rn_noftz(gv[3], q_rcp_7);
                gv[4] = mul_f32_rn_noftz(gv[4], q_rcp_7);
                gv[5] = mul_f32_rn_noftz(gv[5], q_rcp_7);
                gv[6] = mul_f32_rn_noftz(gv[6], q_rcp_7);
                gv[7] = mul_f32_rn_noftz(gv[7], q_rcp_7);
                gv[8] = mul_f32_rn_noftz(gv[8], q_rcp_7);
                gv[9] = mul_f32_rn_noftz(gv[9], q_rcp_7);
                gv[10] = mul_f32_rn_noftz(gv[10], q_rcp_7);
                gv[11] = mul_f32_rn_noftz(gv[11], q_rcp_7);
                gv[12] = mul_f32_rn_noftz(gv[12], q_rcp_7);
                gv[13] = mul_f32_rn_noftz(gv[13], q_rcp_7);
                gv[14] = mul_f32_rn_noftz(gv[14], q_rcp_7);
                gv[15] = mul_f32_rn_noftz(gv[15], q_rcp_7);
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[0]) : "f"(gv[0]), "f"(gv[1]), "f"(gv[2]), "f"(gv[3]), "f"(gv[4]), "f"(gv[5]), "f"(gv[6]), "f"(gv[7]));
                asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(block_codes[1]) : "f"(gv[8]), "f"(gv[9]), "f"(gv[10]), "f"(gv[11]), "f"(gv[12]), "f"(gv[13]), "f"(gv[14]), "f"(gv[15]));
                codes[2] = block_codes[0];
                codes[3] = block_codes[1];
                if (row < M) {
                    *(reinterpret_cast<unsigned char*>(sf + (row * 1088 + f_tile_5 * 8 + 6 + 1)) + (0)) = (unsigned char)(q_sf_byte_7);
                }
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.b32 [%0], {%1, %2, %3, %4}; }" :: "l"(packed + (row * 2176 + f_tile_5 * 16 + 12)), "r"(codes[(0) + 0]), "r"(codes[(0) + 1]), "r"(codes[(0) + 2]), "r"(codes[(0) + 3]), "r"((unsigned int)(row < M)) : "memory");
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
