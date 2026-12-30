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



// CTA-local pipelines have short, resident producer/consumer edges.  Omitting
// suspendTimeHint keeps a miss on the lightweight TRYWAIT retry path; the
// explicit loop still makes this helper blocking until acquire succeeds.
__device__ __forceinline__ void mbarrier_wait(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%0], %1;\n\t"
        "@P1 bra.uni DONE;\n\t"
        "bra.uni LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase) : "memory");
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






__device__ __forceinline__ void tma_2d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_store_2d(
    const void *tmap, int x, int y, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2}], [%3];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(smem_addr) : "memory");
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


__device__ __forceinline__ void tmem_ld_x8(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "r"(tmem_addr));
}



__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(192, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_fp8_e4m3_e5m2_decode_gemm_fdc4e5b011c468450b37(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap C, int M, int N, int K)
{
    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
#if __CUDA_ARCH__ == 1000
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);
#else
    smem = (int)(unsigned long long)__cvta_generic_to_shared(smem_raw);
#endif

    const int mbar_base = smem;
    #define full_addr (mbar_base + 0)
    #define empty_addr (mbar_base + 224)
    #define acc_full_addr (mbar_base + 448)
    #define tmem_dealloc_addr (mbar_base + 456)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 464);
    uint8_t* sm_w = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sm_w_addr = smem + 1024;
    uint8_t* sm_t = reinterpret_cast<uint8_t*>(smem_raw + 230400);
    const int sm_t_addr = smem + 230400;
    __half* sm_c = reinterpret_cast<__half*>(smem_raw + 259072);
    const int sm_c_addr = smem + 259072;

    // Mbarrier init (58 barriers at smem_raw[0..464))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 28 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            mbarrier_init(smem + 152, 1);
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            mbarrier_init(smem + 176, 1);
            mbarrier_init(smem + 184, 1);
            mbarrier_init(smem + 192, 1);
            mbarrier_init(smem + 200, 1);
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            // empty: 28 barriers, init_count=1
            mbarrier_init(smem + 224, 1);
            mbarrier_init(smem + 232, 1);
            mbarrier_init(smem + 240, 1);
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            mbarrier_init(smem + 264, 1);
            mbarrier_init(smem + 272, 1);
            mbarrier_init(smem + 280, 1);
            mbarrier_init(smem + 288, 1);
            mbarrier_init(smem + 296, 1);
            mbarrier_init(smem + 304, 1);
            mbarrier_init(smem + 312, 1);
            mbarrier_init(smem + 320, 1);
            mbarrier_init(smem + 328, 1);
            mbarrier_init(smem + 336, 1);
            mbarrier_init(smem + 344, 1);
            mbarrier_init(smem + 352, 1);
            mbarrier_init(smem + 360, 1);
            mbarrier_init(smem + 368, 1);
            mbarrier_init(smem + 376, 1);
            mbarrier_init(smem + 384, 1);
            mbarrier_init(smem + 392, 1);
            mbarrier_init(smem + 400, 1);
            mbarrier_init(smem + 408, 1);
            mbarrier_init(smem + 416, 1);
            mbarrier_init(smem + 424, 1);
            mbarrier_init(smem + 432, 1);
            mbarrier_init(smem + 440, 1);
            // acc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 448, 1);
            // tmem_dealloc: 1 barriers, init_count=1
            mbarrier_init(smem + 456, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    const unsigned int taddr = 0;
    const unsigned int accum = taddr;

    // ---- Role: epilogue ----
    if (warp <= 3) {
        { // epilogue_main
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            const int epi_warp = warp % 4;
            if (epi_warp == 0) {
                asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&C))) : "memory");
            }
            mbarrier_wait_cluster_hint(acc_full_addr, 0, 10000000);
            asm volatile("tcgen05.fence::after_thread_sync;");
            int row = epi_warp % 2 * 32 + lane;
            float vals_0[8];
            tmem_ld_x8(&vals_0[0], taddr + (unsigned int)(epi_warp * 32 << 16) + 0);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            {
                __half _hval_0 = __float2half_rn(vals_0[0]);
                uint16_t _bits_0 = *(uint16_t*)&_hval_0;
                uint32_t _addr_0 = static_cast<uint32_t>(sm_c_addr + (unsigned int)((epi_warp / 2 * 8 * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_0), "h"(_bits_0) : "memory");
            }
            {
                __half _hval_1 = __float2half_rn(vals_0[1]);
                uint16_t _bits_1 = *(uint16_t*)&_hval_1;
                uint32_t _addr_1 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 1) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_1), "h"(_bits_1) : "memory");
            }
            {
                __half _hval_2 = __float2half_rn(vals_0[2]);
                uint16_t _bits_2 = *(uint16_t*)&_hval_2;
                uint32_t _addr_2 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 2) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_2), "h"(_bits_2) : "memory");
            }
            {
                __half _hval_3 = __float2half_rn(vals_0[3]);
                uint16_t _bits_3 = *(uint16_t*)&_hval_3;
                uint32_t _addr_3 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 3) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_3), "h"(_bits_3) : "memory");
            }
            {
                __half _hval_4 = __float2half_rn(vals_0[4]);
                uint16_t _bits_4 = *(uint16_t*)&_hval_4;
                uint32_t _addr_4 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 4) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_4), "h"(_bits_4) : "memory");
            }
            {
                __half _hval_5 = __float2half_rn(vals_0[5]);
                uint16_t _bits_5 = *(uint16_t*)&_hval_5;
                uint32_t _addr_5 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 5) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_5), "h"(_bits_5) : "memory");
            }
            {
                __half _hval_6 = __float2half_rn(vals_0[6]);
                uint16_t _bits_6 = *(uint16_t*)&_hval_6;
                uint32_t _addr_6 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 6) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_6), "h"(_bits_6) : "memory");
            }
            {
                __half _hval_7 = __float2half_rn(vals_0[7]);
                uint16_t _bits_7 = *(uint16_t*)&_hval_7;
                uint32_t _addr_7 = static_cast<uint32_t>(sm_c_addr + (unsigned int)(((epi_warp / 2 * 8 + 7) * 64 + row) * 2));
                asm volatile("st.shared.b16 [%0], %1;" :: "r"(_addr_7), "h"(_bits_7) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (epi_warp == 0) {
                if (elect_sync()) {
                    tma_store_2d((&C), (int)blockIdx.y * 128 + (cta_rank & 1) * 64, (int)blockIdx.z * 16, sm_c_addr);
                    asm volatile("cp.async.bulk.commit_group;");
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (epi_warp == 0) {
                if (elect_sync()) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(tmem_dealloc_addr), "r"(cta_rank ^ 1) : "memory");
                }
                mbarrier_wait(tmem_dealloc_addr, 0);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(0), "r"(512));
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 4) {
        { // mma_main
            unsigned int stage = 0;
            int k_tiles_m = K / 128;
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            int _tmem_alloc_hold = smem + 464;
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_alloc_hold), "r"(512) : "memory");
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
            unsigned int _phase_full = 0;
            if ((cta_rank & 1) == 0) {
                #pragma unroll 1
                for (int kt = 0; kt < k_tiles_m; kt++) {
                    mbarrier_wait_cluster_hint(full_addr + (stage) * 8, _phase_full, 10000000);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int w_lo = make_warp_uniform((((sm_w_addr) >> 4) & 0x7FFF) + (stage) * 512);
                    int t_lo = make_warp_uniform((((sm_t_addr) >> 4) & 0x7FFF) + (stage) * 64);
                    uint32_t _elected_0 = elect_sync();
                    asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 134480016;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(w_lo), "r"(t_lo), "r"(accum), "r"(((kt == 0) ? 0 : 1)), "r"(_elected_0) : "memory");
                    tcgen05_commit_cg2_multicast_leader(empty_addr + (stage) * 8, (uint16_t)(3 << (cta_rank & 2)), _elected_0);
                    stage += 1;
                    if (stage == 28) { stage = 0; _phase_full ^= 1; }
                }
                elect_commit_cg2_multicast(acc_full_addr, (uint16_t)(3 << (cta_rank & 2)));
            }
        }
    }
    // ---- Role: load ----
    if (warp == 5) {
        { // load_main
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B))) : "memory");
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int stage_1 = 0;
            int v = cta_rank & 1;
            int w_row = make_warp_uniform((int)blockIdx.y * 128 + v * 64);
            int t_row = make_warp_uniform((int)blockIdx.z * 16 + v * 8);
            int k_tiles = K / 128;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int kt_1 = 0; kt_1 < k_tiles; kt_1++) {
                mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                if (elect_sync()) {
                    if (v == 0) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((full_addr + (stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(18432)) : "memory");
                    }
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(sm_w_addr + stage_1 * 8192), "l"((&B)), "r"(kt_1 * 128), "r"(w_row),
                           "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                    tma_2d_gmem2smem_cta2(sm_t_addr + stage_1 * 1024, (&A), kt_1 * 128, t_row, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                }
                stage_1 += 1;
                if (stage_1 == 28) { stage_1 = 0; _phase_empty ^= 1; }
            }
            #pragma unroll 1
            for (int _s = 0; _s < 28; _s++) {
                mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                stage_1 += 1;
                if (stage_1 == 28) { stage_1 = 0; _phase_empty ^= 1; }
            }
        }
    }

    // Cleanup
}

} // extern "C"
