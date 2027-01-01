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





__device__ __forceinline__ void tcgen05_mma_mxf8f6f4_bs_k64_cta2(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
}



__device__ __forceinline__ uint64_t desc_encode(uint64_t x) {
    return (x & 0x7FFFFULL) >> 4ULL;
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




__device__ __forceinline__ void tma_2d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_4d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
}




__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(320, LAUNCH_MIN_BLOCKS) __cluster_dims__(8,1,1) void
kernel_cake_mxfp8_decode_gemm_3ac8c9d83b35df84ec3d(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap SFA, const __grid_constant__ CUtensorMap SFB, __half* __restrict__ C, int M, int N, int K)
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
    #define empty_addr (mbar_base + 112)
    #define acc_full_addr (mbar_base + 224)
    #define red_bar_addr (mbar_base + 232)
    #define tmem_dealloc_addr (mbar_base + 240)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 8;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 8;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 248);
    uint8_t* sm_w = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sm_w_addr = smem + 1024;
    uint8_t* sm_t = reinterpret_cast<uint8_t*>(smem_raw + 230400);
    const int sm_t_addr = smem + 230400;
    uint8_t* _sm_sfw = reinterpret_cast<uint8_t*>(smem_raw + 287744);
    const int sm_sfw_addr = smem + 287744;
    uint8_t* _sm_sft = reinterpret_cast<uint8_t*>(smem_raw + 294912);
    const int sm_sft_addr = smem + 294912;
    float* sm_rv = reinterpret_cast<float*>(smem_raw + 302080);
    const int sm_rv_addr = smem + 302080;

    // Mbarrier init (31 barriers at smem_raw[0..248))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 14 barriers, init_count=1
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
            // empty: 14 barriers, init_count=1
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
            // acc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 224, 1);
            // red_bar: 1 barriers, init_count=1
            mbarrier_init(smem + 232, 1);
            // tmem_dealloc: 1 barriers, init_count=1
            mbarrier_init(smem + 240, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    // Paired allocation requires a live peer. Publish both allocations
    // before any role can consume or deallocate the pair's TMEM.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 8) {
        int _tmem_alloc_hold = smem + 248;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_alloc_hold), "r"(512) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");

    const unsigned int taddr = 0;
    const unsigned int accum = taddr;
    const unsigned int sfw = taddr + 256;
    const unsigned int sft = taddr + 260;

    // ---- Role: epilogue ----
    if (warp <= 7) {
        { // epilogue_main
            const int epi_warp = warp % 4;
            const int half = warp / 4;
            int row = epi_warp * 32 + lane;
            int v_e = cta_rank & 1;
            int split = cta_rank / 2;
            long long col = (long long)((int)blockIdx.y * 256 + v_e * 128 + row);
            int tok0 = (int)blockIdx.z * 64;
            if (warp == 0) {
                if (split == 0) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(24576)) : "memory");
                    }
                }
                if (split == 1) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(24576)) : "memory");
                    }
                }
                if (split == 2) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(24576)) : "memory");
                    }
                }
                if (split == 3) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(24576)) : "memory");
                    }
                }
            }
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            mbarrier_wait_cluster_hint(acc_full_addr, 0, 10000000);
            asm volatile("tcgen05.fence::after_thread_sync;");
            unsigned int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16);
            if (half == 0) {
                float vals_0[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(vals_0[0]), "=f"(vals_0[1]), "=f"(vals_0[2]), "=f"(vals_0[3]), "=f"(vals_0[4]), "=f"(vals_0[5]), "=f"(vals_0[6]), "=f"(vals_0[7]), "=f"(vals_0[8]), "=f"(vals_0[9]), "=f"(vals_0[10]), "=f"(vals_0[11]), "=f"(vals_0[12]), "=f"(vals_0[13]), "=f"(vals_0[14]), "=f"(vals_0[15]), "=f"(vals_0[16]), "=f"(vals_0[17]), "=f"(vals_0[18]), "=f"(vals_0[19]), "=f"(vals_0[20]), "=f"(vals_0[21]), "=f"(vals_0[22]), "=f"(vals_0[23]), "=f"(vals_0[24]), "=f"(vals_0[25]), "=f"(vals_0[26]), "=f"(vals_0[27]), "=f"(vals_0[28]), "=f"(vals_0[29]), "=f"(vals_0[30]), "=f"(vals_0[31])
                    : "r"(lane_addr + 0));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (split != 0) {
                    int sender_0 = ((split > 0) ? split - 1 : split);
                    uint32_t dst_0;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_0) : "r"(sm_rv_addr + (unsigned int)(sender_0 * 8192 + row * 16)), "r"(v_e));
                    uint32_t _mbar_peer_0;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_0) : "r"(red_bar_addr), "r"(v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_0), "r"(__float_as_uint(vals_0[0])), "r"(__float_as_uint(vals_0[1])), "r"(__float_as_uint(vals_0[2])), "r"(__float_as_uint(vals_0[3])), "r"(_mbar_peer_0) : "memory");
                }
                if (split != 0) {
                    int sender_1 = ((split > 0) ? split - 1 : split);
                    uint32_t dst_1;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_1) : "r"(sm_rv_addr + (unsigned int)(sender_1 * 8192 + (128 + row) * 16)), "r"(v_e));
                    uint32_t _mbar_peer_1;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_1) : "r"(red_bar_addr), "r"(v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_1), "r"(__float_as_uint(vals_0[4])), "r"(__float_as_uint(vals_0[5])), "r"(__float_as_uint(vals_0[6])), "r"(__float_as_uint(vals_0[7])), "r"(_mbar_peer_1) : "memory");
                }
                if (split != 0) {
                    int sender_2 = ((split > 0) ? split - 1 : split);
                    uint32_t dst_2;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_2) : "r"(sm_rv_addr + (unsigned int)(sender_2 * 8192 + (256 + row) * 16)), "r"(v_e));
                    uint32_t _mbar_peer_2;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_2) : "r"(red_bar_addr), "r"(v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_2), "r"(__float_as_uint(vals_0[8])), "r"(__float_as_uint(vals_0[9])), "r"(__float_as_uint(vals_0[10])), "r"(__float_as_uint(vals_0[11])), "r"(_mbar_peer_2) : "memory");
                }
                if (split != 0) {
                    int sender_3 = ((split > 0) ? split - 1 : split);
                    uint32_t dst_3;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_3) : "r"(sm_rv_addr + (unsigned int)(sender_3 * 8192 + (384 + row) * 16)), "r"(v_e));
                    uint32_t _mbar_peer_3;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_3) : "r"(red_bar_addr), "r"(v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_3), "r"(__float_as_uint(vals_0[12])), "r"(__float_as_uint(vals_0[13])), "r"(__float_as_uint(vals_0[14])), "r"(__float_as_uint(vals_0[15])), "r"(_mbar_peer_3) : "memory");
                }
                if (split != 1) {
                    int sender_4 = ((split > 1) ? split - 1 : split);
                    uint32_t dst_4;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_4) : "r"(sm_rv_addr + (unsigned int)(sender_4 * 8192 + row * 16)), "r"(2 + v_e));
                    uint32_t _mbar_peer_4;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_4) : "r"(red_bar_addr), "r"(2 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_4), "r"(__float_as_uint(vals_0[16])), "r"(__float_as_uint(vals_0[17])), "r"(__float_as_uint(vals_0[18])), "r"(__float_as_uint(vals_0[19])), "r"(_mbar_peer_4) : "memory");
                }
                if (split != 1) {
                    int sender_5 = ((split > 1) ? split - 1 : split);
                    uint32_t dst_5;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_5) : "r"(sm_rv_addr + (unsigned int)(sender_5 * 8192 + (128 + row) * 16)), "r"(2 + v_e));
                    uint32_t _mbar_peer_5;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_5) : "r"(red_bar_addr), "r"(2 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_5), "r"(__float_as_uint(vals_0[20])), "r"(__float_as_uint(vals_0[21])), "r"(__float_as_uint(vals_0[22])), "r"(__float_as_uint(vals_0[23])), "r"(_mbar_peer_5) : "memory");
                }
                if (split != 1) {
                    int sender_6 = ((split > 1) ? split - 1 : split);
                    uint32_t dst_6;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_6) : "r"(sm_rv_addr + (unsigned int)(sender_6 * 8192 + (256 + row) * 16)), "r"(2 + v_e));
                    uint32_t _mbar_peer_6;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_6) : "r"(red_bar_addr), "r"(2 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_6), "r"(__float_as_uint(vals_0[24])), "r"(__float_as_uint(vals_0[25])), "r"(__float_as_uint(vals_0[26])), "r"(__float_as_uint(vals_0[27])), "r"(_mbar_peer_6) : "memory");
                }
                if (split != 1) {
                    int sender_7 = ((split > 1) ? split - 1 : split);
                    uint32_t dst_7;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_7) : "r"(sm_rv_addr + (unsigned int)(sender_7 * 8192 + (384 + row) * 16)), "r"(2 + v_e));
                    uint32_t _mbar_peer_7;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_7) : "r"(red_bar_addr), "r"(2 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_7), "r"(__float_as_uint(vals_0[28])), "r"(__float_as_uint(vals_0[29])), "r"(__float_as_uint(vals_0[30])), "r"(__float_as_uint(vals_0[31])), "r"(_mbar_peer_7) : "memory");
                }
                float vals_1[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(vals_1[0]), "=f"(vals_1[1]), "=f"(vals_1[2]), "=f"(vals_1[3]), "=f"(vals_1[4]), "=f"(vals_1[5]), "=f"(vals_1[6]), "=f"(vals_1[7]), "=f"(vals_1[8]), "=f"(vals_1[9]), "=f"(vals_1[10]), "=f"(vals_1[11]), "=f"(vals_1[12]), "=f"(vals_1[13]), "=f"(vals_1[14]), "=f"(vals_1[15]), "=f"(vals_1[16]), "=f"(vals_1[17]), "=f"(vals_1[18]), "=f"(vals_1[19]), "=f"(vals_1[20]), "=f"(vals_1[21]), "=f"(vals_1[22]), "=f"(vals_1[23]), "=f"(vals_1[24]), "=f"(vals_1[25]), "=f"(vals_1[26]), "=f"(vals_1[27]), "=f"(vals_1[28]), "=f"(vals_1[29]), "=f"(vals_1[30]), "=f"(vals_1[31])
                    : "r"(lane_addr + 32));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (split != 2) {
                    int sender_8 = ((split > 2) ? split - 1 : split);
                    uint32_t dst_8;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_8) : "r"(sm_rv_addr + (unsigned int)(sender_8 * 8192 + row * 16)), "r"(4 + v_e));
                    uint32_t _mbar_peer_8;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_8) : "r"(red_bar_addr), "r"(4 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_8), "r"(__float_as_uint(vals_1[0])), "r"(__float_as_uint(vals_1[1])), "r"(__float_as_uint(vals_1[2])), "r"(__float_as_uint(vals_1[3])), "r"(_mbar_peer_8) : "memory");
                }
                if (split != 2) {
                    int sender_9 = ((split > 2) ? split - 1 : split);
                    uint32_t dst_9;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_9) : "r"(sm_rv_addr + (unsigned int)(sender_9 * 8192 + (128 + row) * 16)), "r"(4 + v_e));
                    uint32_t _mbar_peer_9;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_9) : "r"(red_bar_addr), "r"(4 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_9), "r"(__float_as_uint(vals_1[4])), "r"(__float_as_uint(vals_1[5])), "r"(__float_as_uint(vals_1[6])), "r"(__float_as_uint(vals_1[7])), "r"(_mbar_peer_9) : "memory");
                }
                if (split != 2) {
                    int sender_10 = ((split > 2) ? split - 1 : split);
                    uint32_t dst_10;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_10) : "r"(sm_rv_addr + (unsigned int)(sender_10 * 8192 + (256 + row) * 16)), "r"(4 + v_e));
                    uint32_t _mbar_peer_10;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_10) : "r"(red_bar_addr), "r"(4 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_10), "r"(__float_as_uint(vals_1[8])), "r"(__float_as_uint(vals_1[9])), "r"(__float_as_uint(vals_1[10])), "r"(__float_as_uint(vals_1[11])), "r"(_mbar_peer_10) : "memory");
                }
                if (split != 2) {
                    int sender_11 = ((split > 2) ? split - 1 : split);
                    uint32_t dst_11;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_11) : "r"(sm_rv_addr + (unsigned int)(sender_11 * 8192 + (384 + row) * 16)), "r"(4 + v_e));
                    uint32_t _mbar_peer_11;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_11) : "r"(red_bar_addr), "r"(4 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_11), "r"(__float_as_uint(vals_1[12])), "r"(__float_as_uint(vals_1[13])), "r"(__float_as_uint(vals_1[14])), "r"(__float_as_uint(vals_1[15])), "r"(_mbar_peer_11) : "memory");
                }
                if (split != 3) {
                    int sender_12 = ((split > 3) ? split - 1 : split);
                    uint32_t dst_12;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_12) : "r"(sm_rv_addr + (unsigned int)(sender_12 * 8192 + row * 16)), "r"(6 + v_e));
                    uint32_t _mbar_peer_12;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_12) : "r"(red_bar_addr), "r"(6 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_12), "r"(__float_as_uint(vals_1[16])), "r"(__float_as_uint(vals_1[17])), "r"(__float_as_uint(vals_1[18])), "r"(__float_as_uint(vals_1[19])), "r"(_mbar_peer_12) : "memory");
                }
                if (split != 3) {
                    int sender_13 = ((split > 3) ? split - 1 : split);
                    uint32_t dst_13;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_13) : "r"(sm_rv_addr + (unsigned int)(sender_13 * 8192 + (128 + row) * 16)), "r"(6 + v_e));
                    uint32_t _mbar_peer_13;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_13) : "r"(red_bar_addr), "r"(6 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_13), "r"(__float_as_uint(vals_1[20])), "r"(__float_as_uint(vals_1[21])), "r"(__float_as_uint(vals_1[22])), "r"(__float_as_uint(vals_1[23])), "r"(_mbar_peer_13) : "memory");
                }
                if (split != 3) {
                    int sender_14 = ((split > 3) ? split - 1 : split);
                    uint32_t dst_14;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_14) : "r"(sm_rv_addr + (unsigned int)(sender_14 * 8192 + (256 + row) * 16)), "r"(6 + v_e));
                    uint32_t _mbar_peer_14;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_14) : "r"(red_bar_addr), "r"(6 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_14), "r"(__float_as_uint(vals_1[24])), "r"(__float_as_uint(vals_1[25])), "r"(__float_as_uint(vals_1[26])), "r"(__float_as_uint(vals_1[27])), "r"(_mbar_peer_14) : "memory");
                }
                if (split != 3) {
                    int sender_15 = ((split > 3) ? split - 1 : split);
                    uint32_t dst_15;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_15) : "r"(sm_rv_addr + (unsigned int)(sender_15 * 8192 + (384 + row) * 16)), "r"(6 + v_e));
                    uint32_t _mbar_peer_15;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_15) : "r"(red_bar_addr), "r"(6 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_15), "r"(__float_as_uint(vals_1[28])), "r"(__float_as_uint(vals_1[29])), "r"(__float_as_uint(vals_1[30])), "r"(__float_as_uint(vals_1[31])), "r"(_mbar_peer_15) : "memory");
                }
            } else {
                if (split == 0) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_0[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(own_0[0]), "=f"(own_0[1]), "=f"(own_0[2]), "=f"(own_0[3]), "=f"(own_0[4]), "=f"(own_0[5]), "=f"(own_0[6]), "=f"(own_0[7]), "=f"(own_0[8]), "=f"(own_0[9]), "=f"(own_0[10]), "=f"(own_0[11]), "=f"(own_0[12]), "=f"(own_0[13]), "=f"(own_0[14]), "=f"(own_0[15]), "=f"(own_0[16]), "=f"(own_0[17]), "=f"(own_0[18]), "=f"(own_0[19]), "=f"(own_0[20]), "=f"(own_0[21]), "=f"(own_0[22]), "=f"(own_0[23]), "=f"(own_0[24]), "=f"(own_0[25]), "=f"(own_0[26]), "=f"(own_0[27]), "=f"(own_0[28]), "=f"(own_0[29]), "=f"(own_0[30]), "=f"(own_0[31])
                        : "r"(lane_addr + 0));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_0[32];
                    float part_0[4];
                    acc_0[0] = own_0[0];
                    acc_0[1] = own_0[1];
                    acc_0[2] = own_0[2];
                    acc_0[3] = own_0[3];
                    acc_0[4] = own_0[4];
                    acc_0[5] = own_0[5];
                    acc_0[6] = own_0[6];
                    acc_0[7] = own_0[7];
                    acc_0[8] = own_0[8];
                    acc_0[9] = own_0[9];
                    acc_0[10] = own_0[10];
                    acc_0[11] = own_0[11];
                    acc_0[12] = own_0[12];
                    acc_0[13] = own_0[13];
                    acc_0[14] = own_0[14];
                    acc_0[15] = own_0[15];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(row * 16)));
                    acc_0[0] = acc_0[0] + part_0[0];
                    acc_0[1] = acc_0[1] + part_0[1];
                    acc_0[2] = acc_0[2] + part_0[2];
                    acc_0[3] = acc_0[3] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((128 + row) * 16)));
                    acc_0[4] = acc_0[4] + part_0[0];
                    acc_0[5] = acc_0[5] + part_0[1];
                    acc_0[6] = acc_0[6] + part_0[2];
                    acc_0[7] = acc_0[7] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((256 + row) * 16)));
                    acc_0[8] = acc_0[8] + part_0[0];
                    acc_0[9] = acc_0[9] + part_0[1];
                    acc_0[10] = acc_0[10] + part_0[2];
                    acc_0[11] = acc_0[11] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((384 + row) * 16)));
                    acc_0[12] = acc_0[12] + part_0[0];
                    acc_0[13] = acc_0[13] + part_0[1];
                    acc_0[14] = acc_0[14] + part_0[2];
                    acc_0[15] = acc_0[15] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + row * 16)));
                    acc_0[0] = acc_0[0] + part_0[0];
                    acc_0[1] = acc_0[1] + part_0[1];
                    acc_0[2] = acc_0[2] + part_0[2];
                    acc_0[3] = acc_0[3] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (128 + row) * 16)));
                    acc_0[4] = acc_0[4] + part_0[0];
                    acc_0[5] = acc_0[5] + part_0[1];
                    acc_0[6] = acc_0[6] + part_0[2];
                    acc_0[7] = acc_0[7] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (256 + row) * 16)));
                    acc_0[8] = acc_0[8] + part_0[0];
                    acc_0[9] = acc_0[9] + part_0[1];
                    acc_0[10] = acc_0[10] + part_0[2];
                    acc_0[11] = acc_0[11] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (384 + row) * 16)));
                    acc_0[12] = acc_0[12] + part_0[0];
                    acc_0[13] = acc_0[13] + part_0[1];
                    acc_0[14] = acc_0[14] + part_0[2];
                    acc_0[15] = acc_0[15] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + row * 16)));
                    acc_0[0] = acc_0[0] + part_0[0];
                    acc_0[1] = acc_0[1] + part_0[1];
                    acc_0[2] = acc_0[2] + part_0[2];
                    acc_0[3] = acc_0[3] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (128 + row) * 16)));
                    acc_0[4] = acc_0[4] + part_0[0];
                    acc_0[5] = acc_0[5] + part_0[1];
                    acc_0[6] = acc_0[6] + part_0[2];
                    acc_0[7] = acc_0[7] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (256 + row) * 16)));
                    acc_0[8] = acc_0[8] + part_0[0];
                    acc_0[9] = acc_0[9] + part_0[1];
                    acc_0[10] = acc_0[10] + part_0[2];
                    acc_0[11] = acc_0[11] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (384 + row) * 16)));
                    acc_0[12] = acc_0[12] + part_0[0];
                    acc_0[13] = acc_0[13] + part_0[1];
                    acc_0[14] = acc_0[14] + part_0[2];
                    acc_0[15] = acc_0[15] + part_0[3];
                    __half* out_0 = C + ((long long)tok0 * (long long)N + col);
                    int live_0 = M - tok0;
                    __half h_0 = (__half)acc_0[0];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 0)), "h"(__half_as_ushort(h_0)), "r"((unsigned int)(0 < live_0)) : "memory");
                    __half h_1 = (__half)acc_0[1];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + N)), "h"(__half_as_ushort(h_1)), "r"((unsigned int)(1 < live_0)) : "memory");
                    __half h_2 = (__half)acc_0[2];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 2 * N)), "h"(__half_as_ushort(h_2)), "r"((unsigned int)(2 < live_0)) : "memory");
                    __half h_3 = (__half)acc_0[3];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 3 * N)), "h"(__half_as_ushort(h_3)), "r"((unsigned int)(3 < live_0)) : "memory");
                    __half h_4 = (__half)acc_0[4];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 4 * N)), "h"(__half_as_ushort(h_4)), "r"((unsigned int)(4 < live_0)) : "memory");
                    __half h_5 = (__half)acc_0[5];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 5 * N)), "h"(__half_as_ushort(h_5)), "r"((unsigned int)(5 < live_0)) : "memory");
                    __half h_6 = (__half)acc_0[6];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 6 * N)), "h"(__half_as_ushort(h_6)), "r"((unsigned int)(6 < live_0)) : "memory");
                    __half h_7 = (__half)acc_0[7];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 7 * N)), "h"(__half_as_ushort(h_7)), "r"((unsigned int)(7 < live_0)) : "memory");
                    __half h_8 = (__half)acc_0[8];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 8 * N)), "h"(__half_as_ushort(h_8)), "r"((unsigned int)(8 < live_0)) : "memory");
                    __half h_9 = (__half)acc_0[9];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 9 * N)), "h"(__half_as_ushort(h_9)), "r"((unsigned int)(9 < live_0)) : "memory");
                    __half h_10 = (__half)acc_0[10];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 10 * N)), "h"(__half_as_ushort(h_10)), "r"((unsigned int)(10 < live_0)) : "memory");
                    __half h_11 = (__half)acc_0[11];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 11 * N)), "h"(__half_as_ushort(h_11)), "r"((unsigned int)(11 < live_0)) : "memory");
                    __half h_12 = (__half)acc_0[12];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 12 * N)), "h"(__half_as_ushort(h_12)), "r"((unsigned int)(12 < live_0)) : "memory");
                    __half h_13 = (__half)acc_0[13];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 13 * N)), "h"(__half_as_ushort(h_13)), "r"((unsigned int)(13 < live_0)) : "memory");
                    __half h_14 = (__half)acc_0[14];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 14 * N)), "h"(__half_as_ushort(h_14)), "r"((unsigned int)(14 < live_0)) : "memory");
                    __half h_15 = (__half)acc_0[15];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 15 * N)), "h"(__half_as_ushort(h_15)), "r"((unsigned int)(15 < live_0)) : "memory");
                }
                if (split == 1) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_1[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(own_1[0]), "=f"(own_1[1]), "=f"(own_1[2]), "=f"(own_1[3]), "=f"(own_1[4]), "=f"(own_1[5]), "=f"(own_1[6]), "=f"(own_1[7]), "=f"(own_1[8]), "=f"(own_1[9]), "=f"(own_1[10]), "=f"(own_1[11]), "=f"(own_1[12]), "=f"(own_1[13]), "=f"(own_1[14]), "=f"(own_1[15]), "=f"(own_1[16]), "=f"(own_1[17]), "=f"(own_1[18]), "=f"(own_1[19]), "=f"(own_1[20]), "=f"(own_1[21]), "=f"(own_1[22]), "=f"(own_1[23]), "=f"(own_1[24]), "=f"(own_1[25]), "=f"(own_1[26]), "=f"(own_1[27]), "=f"(own_1[28]), "=f"(own_1[29]), "=f"(own_1[30]), "=f"(own_1[31])
                        : "r"(lane_addr + 16));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_1[32];
                    float part_1[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(row * 16)));
                    acc_1[0] = part_1[0];
                    acc_1[1] = part_1[1];
                    acc_1[2] = part_1[2];
                    acc_1[3] = part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((128 + row) * 16)));
                    acc_1[4] = part_1[0];
                    acc_1[5] = part_1[1];
                    acc_1[6] = part_1[2];
                    acc_1[7] = part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((256 + row) * 16)));
                    acc_1[8] = part_1[0];
                    acc_1[9] = part_1[1];
                    acc_1[10] = part_1[2];
                    acc_1[11] = part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((384 + row) * 16)));
                    acc_1[12] = part_1[0];
                    acc_1[13] = part_1[1];
                    acc_1[14] = part_1[2];
                    acc_1[15] = part_1[3];
                    acc_1[0] = acc_1[0] + own_1[0];
                    acc_1[1] = acc_1[1] + own_1[1];
                    acc_1[2] = acc_1[2] + own_1[2];
                    acc_1[3] = acc_1[3] + own_1[3];
                    acc_1[4] = acc_1[4] + own_1[4];
                    acc_1[5] = acc_1[5] + own_1[5];
                    acc_1[6] = acc_1[6] + own_1[6];
                    acc_1[7] = acc_1[7] + own_1[7];
                    acc_1[8] = acc_1[8] + own_1[8];
                    acc_1[9] = acc_1[9] + own_1[9];
                    acc_1[10] = acc_1[10] + own_1[10];
                    acc_1[11] = acc_1[11] + own_1[11];
                    acc_1[12] = acc_1[12] + own_1[12];
                    acc_1[13] = acc_1[13] + own_1[13];
                    acc_1[14] = acc_1[14] + own_1[14];
                    acc_1[15] = acc_1[15] + own_1[15];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + row * 16)));
                    acc_1[0] = acc_1[0] + part_1[0];
                    acc_1[1] = acc_1[1] + part_1[1];
                    acc_1[2] = acc_1[2] + part_1[2];
                    acc_1[3] = acc_1[3] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (128 + row) * 16)));
                    acc_1[4] = acc_1[4] + part_1[0];
                    acc_1[5] = acc_1[5] + part_1[1];
                    acc_1[6] = acc_1[6] + part_1[2];
                    acc_1[7] = acc_1[7] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (256 + row) * 16)));
                    acc_1[8] = acc_1[8] + part_1[0];
                    acc_1[9] = acc_1[9] + part_1[1];
                    acc_1[10] = acc_1[10] + part_1[2];
                    acc_1[11] = acc_1[11] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (384 + row) * 16)));
                    acc_1[12] = acc_1[12] + part_1[0];
                    acc_1[13] = acc_1[13] + part_1[1];
                    acc_1[14] = acc_1[14] + part_1[2];
                    acc_1[15] = acc_1[15] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + row * 16)));
                    acc_1[0] = acc_1[0] + part_1[0];
                    acc_1[1] = acc_1[1] + part_1[1];
                    acc_1[2] = acc_1[2] + part_1[2];
                    acc_1[3] = acc_1[3] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (128 + row) * 16)));
                    acc_1[4] = acc_1[4] + part_1[0];
                    acc_1[5] = acc_1[5] + part_1[1];
                    acc_1[6] = acc_1[6] + part_1[2];
                    acc_1[7] = acc_1[7] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (256 + row) * 16)));
                    acc_1[8] = acc_1[8] + part_1[0];
                    acc_1[9] = acc_1[9] + part_1[1];
                    acc_1[10] = acc_1[10] + part_1[2];
                    acc_1[11] = acc_1[11] + part_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (384 + row) * 16)));
                    acc_1[12] = acc_1[12] + part_1[0];
                    acc_1[13] = acc_1[13] + part_1[1];
                    acc_1[14] = acc_1[14] + part_1[2];
                    acc_1[15] = acc_1[15] + part_1[3];
                    __half* out_1 = C + ((long long)(tok0 + 16) * (long long)N + col);
                    int live_1 = M - (tok0 + 16);
                    __half h_16 = (__half)acc_1[0];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 0)), "h"(__half_as_ushort(h_16)), "r"((unsigned int)(0 < live_1)) : "memory");
                    __half h_17 = (__half)acc_1[1];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + N)), "h"(__half_as_ushort(h_17)), "r"((unsigned int)(1 < live_1)) : "memory");
                    __half h_18 = (__half)acc_1[2];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 2 * N)), "h"(__half_as_ushort(h_18)), "r"((unsigned int)(2 < live_1)) : "memory");
                    __half h_19 = (__half)acc_1[3];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 3 * N)), "h"(__half_as_ushort(h_19)), "r"((unsigned int)(3 < live_1)) : "memory");
                    __half h_20 = (__half)acc_1[4];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 4 * N)), "h"(__half_as_ushort(h_20)), "r"((unsigned int)(4 < live_1)) : "memory");
                    __half h_21 = (__half)acc_1[5];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 5 * N)), "h"(__half_as_ushort(h_21)), "r"((unsigned int)(5 < live_1)) : "memory");
                    __half h_22 = (__half)acc_1[6];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 6 * N)), "h"(__half_as_ushort(h_22)), "r"((unsigned int)(6 < live_1)) : "memory");
                    __half h_23 = (__half)acc_1[7];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 7 * N)), "h"(__half_as_ushort(h_23)), "r"((unsigned int)(7 < live_1)) : "memory");
                    __half h_24 = (__half)acc_1[8];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 8 * N)), "h"(__half_as_ushort(h_24)), "r"((unsigned int)(8 < live_1)) : "memory");
                    __half h_25 = (__half)acc_1[9];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 9 * N)), "h"(__half_as_ushort(h_25)), "r"((unsigned int)(9 < live_1)) : "memory");
                    __half h_26 = (__half)acc_1[10];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 10 * N)), "h"(__half_as_ushort(h_26)), "r"((unsigned int)(10 < live_1)) : "memory");
                    __half h_27 = (__half)acc_1[11];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 11 * N)), "h"(__half_as_ushort(h_27)), "r"((unsigned int)(11 < live_1)) : "memory");
                    __half h_28 = (__half)acc_1[12];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 12 * N)), "h"(__half_as_ushort(h_28)), "r"((unsigned int)(12 < live_1)) : "memory");
                    __half h_29 = (__half)acc_1[13];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 13 * N)), "h"(__half_as_ushort(h_29)), "r"((unsigned int)(13 < live_1)) : "memory");
                    __half h_30 = (__half)acc_1[14];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 14 * N)), "h"(__half_as_ushort(h_30)), "r"((unsigned int)(14 < live_1)) : "memory");
                    __half h_31 = (__half)acc_1[15];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 15 * N)), "h"(__half_as_ushort(h_31)), "r"((unsigned int)(15 < live_1)) : "memory");
                }
                if (split == 2) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_2[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(own_2[0]), "=f"(own_2[1]), "=f"(own_2[2]), "=f"(own_2[3]), "=f"(own_2[4]), "=f"(own_2[5]), "=f"(own_2[6]), "=f"(own_2[7]), "=f"(own_2[8]), "=f"(own_2[9]), "=f"(own_2[10]), "=f"(own_2[11]), "=f"(own_2[12]), "=f"(own_2[13]), "=f"(own_2[14]), "=f"(own_2[15]), "=f"(own_2[16]), "=f"(own_2[17]), "=f"(own_2[18]), "=f"(own_2[19]), "=f"(own_2[20]), "=f"(own_2[21]), "=f"(own_2[22]), "=f"(own_2[23]), "=f"(own_2[24]), "=f"(own_2[25]), "=f"(own_2[26]), "=f"(own_2[27]), "=f"(own_2[28]), "=f"(own_2[29]), "=f"(own_2[30]), "=f"(own_2[31])
                        : "r"(lane_addr + 32));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_2[32];
                    float part_2[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(row * 16)));
                    acc_2[0] = part_2[0];
                    acc_2[1] = part_2[1];
                    acc_2[2] = part_2[2];
                    acc_2[3] = part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((128 + row) * 16)));
                    acc_2[4] = part_2[0];
                    acc_2[5] = part_2[1];
                    acc_2[6] = part_2[2];
                    acc_2[7] = part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((256 + row) * 16)));
                    acc_2[8] = part_2[0];
                    acc_2[9] = part_2[1];
                    acc_2[10] = part_2[2];
                    acc_2[11] = part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((384 + row) * 16)));
                    acc_2[12] = part_2[0];
                    acc_2[13] = part_2[1];
                    acc_2[14] = part_2[2];
                    acc_2[15] = part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + row * 16)));
                    acc_2[0] = acc_2[0] + part_2[0];
                    acc_2[1] = acc_2[1] + part_2[1];
                    acc_2[2] = acc_2[2] + part_2[2];
                    acc_2[3] = acc_2[3] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (128 + row) * 16)));
                    acc_2[4] = acc_2[4] + part_2[0];
                    acc_2[5] = acc_2[5] + part_2[1];
                    acc_2[6] = acc_2[6] + part_2[2];
                    acc_2[7] = acc_2[7] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (256 + row) * 16)));
                    acc_2[8] = acc_2[8] + part_2[0];
                    acc_2[9] = acc_2[9] + part_2[1];
                    acc_2[10] = acc_2[10] + part_2[2];
                    acc_2[11] = acc_2[11] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (384 + row) * 16)));
                    acc_2[12] = acc_2[12] + part_2[0];
                    acc_2[13] = acc_2[13] + part_2[1];
                    acc_2[14] = acc_2[14] + part_2[2];
                    acc_2[15] = acc_2[15] + part_2[3];
                    acc_2[0] = acc_2[0] + own_2[0];
                    acc_2[1] = acc_2[1] + own_2[1];
                    acc_2[2] = acc_2[2] + own_2[2];
                    acc_2[3] = acc_2[3] + own_2[3];
                    acc_2[4] = acc_2[4] + own_2[4];
                    acc_2[5] = acc_2[5] + own_2[5];
                    acc_2[6] = acc_2[6] + own_2[6];
                    acc_2[7] = acc_2[7] + own_2[7];
                    acc_2[8] = acc_2[8] + own_2[8];
                    acc_2[9] = acc_2[9] + own_2[9];
                    acc_2[10] = acc_2[10] + own_2[10];
                    acc_2[11] = acc_2[11] + own_2[11];
                    acc_2[12] = acc_2[12] + own_2[12];
                    acc_2[13] = acc_2[13] + own_2[13];
                    acc_2[14] = acc_2[14] + own_2[14];
                    acc_2[15] = acc_2[15] + own_2[15];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + row * 16)));
                    acc_2[0] = acc_2[0] + part_2[0];
                    acc_2[1] = acc_2[1] + part_2[1];
                    acc_2[2] = acc_2[2] + part_2[2];
                    acc_2[3] = acc_2[3] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (128 + row) * 16)));
                    acc_2[4] = acc_2[4] + part_2[0];
                    acc_2[5] = acc_2[5] + part_2[1];
                    acc_2[6] = acc_2[6] + part_2[2];
                    acc_2[7] = acc_2[7] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (256 + row) * 16)));
                    acc_2[8] = acc_2[8] + part_2[0];
                    acc_2[9] = acc_2[9] + part_2[1];
                    acc_2[10] = acc_2[10] + part_2[2];
                    acc_2[11] = acc_2[11] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (384 + row) * 16)));
                    acc_2[12] = acc_2[12] + part_2[0];
                    acc_2[13] = acc_2[13] + part_2[1];
                    acc_2[14] = acc_2[14] + part_2[2];
                    acc_2[15] = acc_2[15] + part_2[3];
                    __half* out_2 = C + ((long long)(tok0 + 32) * (long long)N + col);
                    int live_2 = M - (tok0 + 32);
                    __half h_32 = (__half)acc_2[0];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 0)), "h"(__half_as_ushort(h_32)), "r"((unsigned int)(0 < live_2)) : "memory");
                    __half h_33 = (__half)acc_2[1];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + N)), "h"(__half_as_ushort(h_33)), "r"((unsigned int)(1 < live_2)) : "memory");
                    __half h_34 = (__half)acc_2[2];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 2 * N)), "h"(__half_as_ushort(h_34)), "r"((unsigned int)(2 < live_2)) : "memory");
                    __half h_35 = (__half)acc_2[3];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 3 * N)), "h"(__half_as_ushort(h_35)), "r"((unsigned int)(3 < live_2)) : "memory");
                    __half h_36 = (__half)acc_2[4];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 4 * N)), "h"(__half_as_ushort(h_36)), "r"((unsigned int)(4 < live_2)) : "memory");
                    __half h_37 = (__half)acc_2[5];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 5 * N)), "h"(__half_as_ushort(h_37)), "r"((unsigned int)(5 < live_2)) : "memory");
                    __half h_38 = (__half)acc_2[6];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 6 * N)), "h"(__half_as_ushort(h_38)), "r"((unsigned int)(6 < live_2)) : "memory");
                    __half h_39 = (__half)acc_2[7];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 7 * N)), "h"(__half_as_ushort(h_39)), "r"((unsigned int)(7 < live_2)) : "memory");
                    __half h_40 = (__half)acc_2[8];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 8 * N)), "h"(__half_as_ushort(h_40)), "r"((unsigned int)(8 < live_2)) : "memory");
                    __half h_41 = (__half)acc_2[9];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 9 * N)), "h"(__half_as_ushort(h_41)), "r"((unsigned int)(9 < live_2)) : "memory");
                    __half h_42 = (__half)acc_2[10];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 10 * N)), "h"(__half_as_ushort(h_42)), "r"((unsigned int)(10 < live_2)) : "memory");
                    __half h_43 = (__half)acc_2[11];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 11 * N)), "h"(__half_as_ushort(h_43)), "r"((unsigned int)(11 < live_2)) : "memory");
                    __half h_44 = (__half)acc_2[12];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 12 * N)), "h"(__half_as_ushort(h_44)), "r"((unsigned int)(12 < live_2)) : "memory");
                    __half h_45 = (__half)acc_2[13];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 13 * N)), "h"(__half_as_ushort(h_45)), "r"((unsigned int)(13 < live_2)) : "memory");
                    __half h_46 = (__half)acc_2[14];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 14 * N)), "h"(__half_as_ushort(h_46)), "r"((unsigned int)(14 < live_2)) : "memory");
                    __half h_47 = (__half)acc_2[15];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 15 * N)), "h"(__half_as_ushort(h_47)), "r"((unsigned int)(15 < live_2)) : "memory");
                }
                if (split == 3) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_3[32];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(own_3[0]), "=f"(own_3[1]), "=f"(own_3[2]), "=f"(own_3[3]), "=f"(own_3[4]), "=f"(own_3[5]), "=f"(own_3[6]), "=f"(own_3[7]), "=f"(own_3[8]), "=f"(own_3[9]), "=f"(own_3[10]), "=f"(own_3[11]), "=f"(own_3[12]), "=f"(own_3[13]), "=f"(own_3[14]), "=f"(own_3[15]), "=f"(own_3[16]), "=f"(own_3[17]), "=f"(own_3[18]), "=f"(own_3[19]), "=f"(own_3[20]), "=f"(own_3[21]), "=f"(own_3[22]), "=f"(own_3[23]), "=f"(own_3[24]), "=f"(own_3[25]), "=f"(own_3[26]), "=f"(own_3[27]), "=f"(own_3[28]), "=f"(own_3[29]), "=f"(own_3[30]), "=f"(own_3[31])
                        : "r"(lane_addr + 48));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_3[32];
                    float part_3[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(row * 16)));
                    acc_3[0] = part_3[0];
                    acc_3[1] = part_3[1];
                    acc_3[2] = part_3[2];
                    acc_3[3] = part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((128 + row) * 16)));
                    acc_3[4] = part_3[0];
                    acc_3[5] = part_3[1];
                    acc_3[6] = part_3[2];
                    acc_3[7] = part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((256 + row) * 16)));
                    acc_3[8] = part_3[0];
                    acc_3[9] = part_3[1];
                    acc_3[10] = part_3[2];
                    acc_3[11] = part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)((384 + row) * 16)));
                    acc_3[12] = part_3[0];
                    acc_3[13] = part_3[1];
                    acc_3[14] = part_3[2];
                    acc_3[15] = part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + row * 16)));
                    acc_3[0] = acc_3[0] + part_3[0];
                    acc_3[1] = acc_3[1] + part_3[1];
                    acc_3[2] = acc_3[2] + part_3[2];
                    acc_3[3] = acc_3[3] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (128 + row) * 16)));
                    acc_3[4] = acc_3[4] + part_3[0];
                    acc_3[5] = acc_3[5] + part_3[1];
                    acc_3[6] = acc_3[6] + part_3[2];
                    acc_3[7] = acc_3[7] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (256 + row) * 16)));
                    acc_3[8] = acc_3[8] + part_3[0];
                    acc_3[9] = acc_3[9] + part_3[1];
                    acc_3[10] = acc_3[10] + part_3[2];
                    acc_3[11] = acc_3[11] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(8192 + (384 + row) * 16)));
                    acc_3[12] = acc_3[12] + part_3[0];
                    acc_3[13] = acc_3[13] + part_3[1];
                    acc_3[14] = acc_3[14] + part_3[2];
                    acc_3[15] = acc_3[15] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + row * 16)));
                    acc_3[0] = acc_3[0] + part_3[0];
                    acc_3[1] = acc_3[1] + part_3[1];
                    acc_3[2] = acc_3[2] + part_3[2];
                    acc_3[3] = acc_3[3] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (128 + row) * 16)));
                    acc_3[4] = acc_3[4] + part_3[0];
                    acc_3[5] = acc_3[5] + part_3[1];
                    acc_3[6] = acc_3[6] + part_3[2];
                    acc_3[7] = acc_3[7] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (256 + row) * 16)));
                    acc_3[8] = acc_3[8] + part_3[0];
                    acc_3[9] = acc_3[9] + part_3[1];
                    acc_3[10] = acc_3[10] + part_3[2];
                    acc_3[11] = acc_3[11] + part_3[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(16384 + (384 + row) * 16)));
                    acc_3[12] = acc_3[12] + part_3[0];
                    acc_3[13] = acc_3[13] + part_3[1];
                    acc_3[14] = acc_3[14] + part_3[2];
                    acc_3[15] = acc_3[15] + part_3[3];
                    acc_3[0] = acc_3[0] + own_3[0];
                    acc_3[1] = acc_3[1] + own_3[1];
                    acc_3[2] = acc_3[2] + own_3[2];
                    acc_3[3] = acc_3[3] + own_3[3];
                    acc_3[4] = acc_3[4] + own_3[4];
                    acc_3[5] = acc_3[5] + own_3[5];
                    acc_3[6] = acc_3[6] + own_3[6];
                    acc_3[7] = acc_3[7] + own_3[7];
                    acc_3[8] = acc_3[8] + own_3[8];
                    acc_3[9] = acc_3[9] + own_3[9];
                    acc_3[10] = acc_3[10] + own_3[10];
                    acc_3[11] = acc_3[11] + own_3[11];
                    acc_3[12] = acc_3[12] + own_3[12];
                    acc_3[13] = acc_3[13] + own_3[13];
                    acc_3[14] = acc_3[14] + own_3[14];
                    acc_3[15] = acc_3[15] + own_3[15];
                    __half* out_3 = C + ((long long)(tok0 + 48) * (long long)N + col);
                    int live_3 = M - (tok0 + 48);
                    __half h_48 = (__half)acc_3[0];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 0)), "h"(__half_as_ushort(h_48)), "r"((unsigned int)(0 < live_3)) : "memory");
                    __half h_49 = (__half)acc_3[1];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + N)), "h"(__half_as_ushort(h_49)), "r"((unsigned int)(1 < live_3)) : "memory");
                    __half h_50 = (__half)acc_3[2];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 2 * N)), "h"(__half_as_ushort(h_50)), "r"((unsigned int)(2 < live_3)) : "memory");
                    __half h_51 = (__half)acc_3[3];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 3 * N)), "h"(__half_as_ushort(h_51)), "r"((unsigned int)(3 < live_3)) : "memory");
                    __half h_52 = (__half)acc_3[4];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 4 * N)), "h"(__half_as_ushort(h_52)), "r"((unsigned int)(4 < live_3)) : "memory");
                    __half h_53 = (__half)acc_3[5];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 5 * N)), "h"(__half_as_ushort(h_53)), "r"((unsigned int)(5 < live_3)) : "memory");
                    __half h_54 = (__half)acc_3[6];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 6 * N)), "h"(__half_as_ushort(h_54)), "r"((unsigned int)(6 < live_3)) : "memory");
                    __half h_55 = (__half)acc_3[7];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 7 * N)), "h"(__half_as_ushort(h_55)), "r"((unsigned int)(7 < live_3)) : "memory");
                    __half h_56 = (__half)acc_3[8];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 8 * N)), "h"(__half_as_ushort(h_56)), "r"((unsigned int)(8 < live_3)) : "memory");
                    __half h_57 = (__half)acc_3[9];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 9 * N)), "h"(__half_as_ushort(h_57)), "r"((unsigned int)(9 < live_3)) : "memory");
                    __half h_58 = (__half)acc_3[10];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 10 * N)), "h"(__half_as_ushort(h_58)), "r"((unsigned int)(10 < live_3)) : "memory");
                    __half h_59 = (__half)acc_3[11];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 11 * N)), "h"(__half_as_ushort(h_59)), "r"((unsigned int)(11 < live_3)) : "memory");
                    __half h_60 = (__half)acc_3[12];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 12 * N)), "h"(__half_as_ushort(h_60)), "r"((unsigned int)(12 < live_3)) : "memory");
                    __half h_61 = (__half)acc_3[13];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 13 * N)), "h"(__half_as_ushort(h_61)), "r"((unsigned int)(13 < live_3)) : "memory");
                    __half h_62 = (__half)acc_3[14];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 14 * N)), "h"(__half_as_ushort(h_62)), "r"((unsigned int)(14 < live_3)) : "memory");
                    __half h_63 = (__half)acc_3[15];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 15 * N)), "h"(__half_as_ushort(h_63)), "r"((unsigned int)(15 < live_3)) : "memory");
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            if (warp == 0) {
                if (elect_sync()) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(tmem_dealloc_addr), "r"(cta_rank ^ 1) : "memory");
                }
                mbarrier_wait_cluster_hint(tmem_dealloc_addr, 0, 10000000);
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(0), "r"(512));
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 8) {
        { // mma_main
            unsigned int stage = 0;
            int k_tiles = K / 128;
            int split_1 = cta_rank / 2;
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int _phase_full = 0;
            if ((cta_rank & 1) == 0) {
                #pragma unroll 1
                for (int kt = split_1 * k_tiles / 4; kt < (split_1 + 1) * k_tiles / 4; kt++) {
                    mbarrier_wait_cluster_hint(full_addr + (stage) * 8, _phase_full, 10000000);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    uint32_t _elected_0 = elect_sync();
                    tcgen05_cp_32x128b_warpx4_cta2_leader(sfw, make_sf_cp_desc_lo_sbo128((((sm_sfw_addr) >> 4) + (stage) * 32)), _elected_0);
                    tcgen05_cp_32x128b_warpx4_cta2_leader(sft, make_sf_cp_desc_lo_sbo128((((sm_sft_addr) >> 4) + (stage) * 32)), _elected_0);
                    int w_lo_0 = make_warp_uniform((((sm_w_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                    int t_lo_0 = make_warp_uniform((((sm_t_addr) >> 4) & 0x7FFF) + (stage) * 256);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)w_lo_0) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)t_lo_0) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf8f6f4_bs_k64_cta2(accum, a_desc + 0, b_desc + 0,
                                0x90900000U, (int)((sfw + 0 + 0)), (int)((sft + 0 + 0)), ((kt == split_1 * k_tiles / 4) ? 0 : 1));
                            tcgen05_mma_mxf8f6f4_bs_k64_cta2(accum, a_desc + 4, b_desc + 4,
                                0xd0900020U, (int)((sfw + 0 + 0) | 0x80000000), (int)((sft + 0 + 0) | 0x80000000), 1);
                        }
                    }
                    elect_commit_cg2_multicast(empty_addr + (stage) * 8, (uint16_t)(3 << cta_rank / 2 * 2));
                    stage += 1;
                    if (stage == 14) { stage = 0; _phase_full ^= 1; }
                }
                elect_commit_cg2_multicast(acc_full_addr, (uint16_t)(3 << cta_rank / 2 * 2));
            }
        }
    }
    // ---- Role: load ----
    if (warp == 9) {
        { // load_main
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&SFA))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&SFB))) : "memory");
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int stage_1 = 0;
            int v = cta_rank & 1;
            int w_blk = make_warp_uniform((int)blockIdx.y * 2 + v);
            int t_row = make_warp_uniform((int)blockIdx.z * 64 + v * 32);
            int t_blk = make_warp_uniform((int)blockIdx.z * 64 / 128);
            int k_tiles_1 = K / 128;
            int split_2 = cta_rank / 2;
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int kt_1 = split_2 * k_tiles_1 / 4; kt_1 < (split_2 + 1) * k_tiles_1 / 4; kt_1++) {
                mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                if (elect_sync()) {
                    if (v == 0) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((full_addr + (stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(43008)) : "memory");
                    }
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(sm_w_addr + stage_1 * 16384), "l"((&B)), "r"(kt_1 * 128), "r"(w_blk * 128),
                           "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                    asm volatile(
                        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                        " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                        :: "r"(sm_sfw_addr + stage_1 * 512), "l"((&SFB)), "r"(0), "r"(kt_1), "r"(w_blk),
                           "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                    tma_2d_gmem2smem_cta2(sm_t_addr + stage_1 * 4096, (&A), kt_1 * 128, t_row, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                    tma_4d_gmem2smem_cta2(sm_sft_addr + stage_1 * 512, (&SFA), 0, t_blk, kt_1, 0, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                }
                stage_1 += 1;
                if (stage_1 == 14) { stage_1 = 0; _phase_empty ^= 1; }
            }
            #pragma unroll 1
            for (int _s = 0; _s < 14; _s++) {
                mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                stage_1 += 1;
                if (stage_1 == 14) { stage_1 = 0; _phase_empty ^= 1; }
            }
        }
    }

    // Cleanup
}

} // extern "C"
