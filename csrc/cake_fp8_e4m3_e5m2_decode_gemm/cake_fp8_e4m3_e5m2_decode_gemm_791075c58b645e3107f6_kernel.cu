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


__device__ __forceinline__ void elect_commit(int mbar_addr) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(mbar_addr));
}



__device__ __forceinline__ void mbarrier_arrive_expect_tx(int mbar_addr, uint32_t bytes) {
    asm volatile(
        "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
        :: "r"(mbar_addr), "r"(bytes) : "memory");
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



__device__ __forceinline__ void tcgen05_commit_leader(
    int mbar_addr, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "setp.ne.b32 leader, %1, 0;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(leader) : "memory");
}


__device__ __forceinline__ void tmem_ld_x16(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32"
        " {%0, %1, %2, %3, %4, %5, %6, %7,"
        "  %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=f"(dst[0]),  "=f"(dst[1]),  "=f"(dst[2]),  "=f"(dst[3]),
          "=f"(dst[4]),  "=f"(dst[5]),  "=f"(dst[6]),  "=f"(dst[7]),
          "=f"(dst[8]),  "=f"(dst[9]),  "=f"(dst[10]), "=f"(dst[11]),
          "=f"(dst[12]), "=f"(dst[13]), "=f"(dst[14]), "=f"(dst[15])
        : "r"(tmem_addr));
}



__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(192, LAUNCH_MIN_BLOCKS) __cluster_dims__(8,1,1) void
kernel_cake_fp8_e4m3_e5m2_decode_gemm_791075c58b645e3107f6(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, __half* __restrict__ C, int M, int N, int K)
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
    #define empty_addr (mbar_base + 56)
    #define acc_full_addr (mbar_base + 112)
    #define red_bar_addr (mbar_base + 120)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 8;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 8;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 128);
    uint8_t* sm_w = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sm_w_addr = smem + 1024;
    uint8_t* sm_t = reinterpret_cast<uint8_t*>(smem_raw + 115712);
    const int sm_t_addr = smem + 115712;
    float* sm_red = reinterpret_cast<float*>(smem_raw + 130048);
    const int sm_red_addr = smem + 130048;

    // Mbarrier init (16 barriers at smem_raw[0..128))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 7 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            // empty: 7 barriers, init_count=1
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            // acc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 112, 1);
            // red_bar: 1 barriers, init_count=1
            mbarrier_init(smem + 120, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    const unsigned int taddr = 0;
    const unsigned int accum = taddr;

    // ---- Role: epilogue ----
    if (warp <= 3) {
        { // epilogue_main
            const int epi_warp = warp % 4;
            int row = epi_warp * 32 + lane;
            int rank = cta_rank;
            long long col = (long long)((int)blockIdx.y * 128 + row);
            int tok0 = (int)blockIdx.z * 16;
            if (epi_warp == 0) {
                if (rank == 0) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 1) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 2) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 3) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 4) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 5) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 6) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
                if (rank == 7) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(7168)) : "memory");
                    }
                }
            }
            mbarrier_wait(acc_full_addr, 0);
            asm volatile("tcgen05.fence::after_thread_sync;");
            unsigned int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16);
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            float vals_0[16];
            tmem_ld_x16(&vals_0[0], lane_addr + 0);
            asm volatile("tcgen05.wait::ld.sync.aligned;");
            if (rank != 0) {
                int sender_0 = ((rank > 0) ? rank - 1 : rank);
                uint32_t dst_0;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_0) : "r"(sm_red_addr + (unsigned int)(sender_0 * 1024 + row * 8)), "r"(0));
                uint32_t _mbar_peer_0;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_0) : "r"(red_bar_addr), "r"(0));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_0), "r"(__float_as_uint(vals_0[0])), "r"(__float_as_uint(vals_0[1])), "r"(_mbar_peer_0) : "memory");
            }
            if (rank != 1) {
                int sender_1 = ((rank > 1) ? rank - 1 : rank);
                uint32_t dst_1;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_1) : "r"(sm_red_addr + (unsigned int)(sender_1 * 1024 + row * 8)), "r"(1));
                uint32_t _mbar_peer_1;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_1) : "r"(red_bar_addr), "r"(1));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_1), "r"(__float_as_uint(vals_0[2])), "r"(__float_as_uint(vals_0[3])), "r"(_mbar_peer_1) : "memory");
            }
            if (rank != 2) {
                int sender_2 = ((rank > 2) ? rank - 1 : rank);
                uint32_t dst_2;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_2) : "r"(sm_red_addr + (unsigned int)(sender_2 * 1024 + row * 8)), "r"(2));
                uint32_t _mbar_peer_2;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_2) : "r"(red_bar_addr), "r"(2));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_2), "r"(__float_as_uint(vals_0[4])), "r"(__float_as_uint(vals_0[5])), "r"(_mbar_peer_2) : "memory");
            }
            if (rank != 3) {
                int sender_3 = ((rank > 3) ? rank - 1 : rank);
                uint32_t dst_3;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_3) : "r"(sm_red_addr + (unsigned int)(sender_3 * 1024 + row * 8)), "r"(3));
                uint32_t _mbar_peer_3;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_3) : "r"(red_bar_addr), "r"(3));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_3), "r"(__float_as_uint(vals_0[6])), "r"(__float_as_uint(vals_0[7])), "r"(_mbar_peer_3) : "memory");
            }
            if (rank != 4) {
                int sender_4 = ((rank > 4) ? rank - 1 : rank);
                uint32_t dst_4;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_4) : "r"(sm_red_addr + (unsigned int)(sender_4 * 1024 + row * 8)), "r"(4));
                uint32_t _mbar_peer_4;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_4) : "r"(red_bar_addr), "r"(4));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_4), "r"(__float_as_uint(vals_0[8])), "r"(__float_as_uint(vals_0[9])), "r"(_mbar_peer_4) : "memory");
            }
            if (rank != 5) {
                int sender_5 = ((rank > 5) ? rank - 1 : rank);
                uint32_t dst_5;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_5) : "r"(sm_red_addr + (unsigned int)(sender_5 * 1024 + row * 8)), "r"(5));
                uint32_t _mbar_peer_5;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_5) : "r"(red_bar_addr), "r"(5));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_5), "r"(__float_as_uint(vals_0[10])), "r"(__float_as_uint(vals_0[11])), "r"(_mbar_peer_5) : "memory");
            }
            if (rank != 6) {
                int sender_6 = ((rank > 6) ? rank - 1 : rank);
                uint32_t dst_6;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_6) : "r"(sm_red_addr + (unsigned int)(sender_6 * 1024 + row * 8)), "r"(6));
                uint32_t _mbar_peer_6;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_6) : "r"(red_bar_addr), "r"(6));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_6), "r"(__float_as_uint(vals_0[12])), "r"(__float_as_uint(vals_0[13])), "r"(_mbar_peer_6) : "memory");
            }
            if (rank != 7) {
                int sender_7 = ((rank > 7) ? rank - 1 : rank);
                uint32_t dst_7;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_7) : "r"(sm_red_addr + (unsigned int)(sender_7 * 1024 + row * 8)), "r"(7));
                uint32_t _mbar_peer_7;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_7) : "r"(red_bar_addr), "r"(7));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                    :: "r"(dst_7), "r"(__float_as_uint(vals_0[14])), "r"(__float_as_uint(vals_0[15])), "r"(_mbar_peer_7) : "memory");
            }
            mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
            if (rank == 0) {
                float own_0[16];
                tmem_ld_x16(&own_0[0], lane_addr + 0);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_0[16];
                float part_0[2];
                acc_0[0] = own_0[0];
                acc_0[1] = own_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_0[0] = acc_0[0] + part_0[0];
                acc_0[1] = acc_0[1] + part_0[1];
                __half* out_0 = C + ((long long)tok0 * (long long)N + col);
                int live_0 = M - tok0;
                __half h_0 = (__half)acc_0[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + 0)), "h"(__half_as_ushort(h_0)), "r"((unsigned int)(0 < live_0)) : "memory");
                __half h_1 = (__half)acc_0[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_0 + N)), "h"(__half_as_ushort(h_1)), "r"((unsigned int)(1 < live_0)) : "memory");
            }
            if (rank == 1) {
                float own_1[16];
                tmem_ld_x16(&own_1[0], lane_addr + 2);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_1[16];
                float part_1[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_1[0] = part_1[0];
                acc_1[1] = part_1[1];
                acc_1[0] = acc_1[0] + own_1[0];
                acc_1[1] = acc_1[1] + own_1[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_1[0] = acc_1[0] + part_1[0];
                acc_1[1] = acc_1[1] + part_1[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_1[0] = acc_1[0] + part_1[0];
                acc_1[1] = acc_1[1] + part_1[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_1[0] = acc_1[0] + part_1[0];
                acc_1[1] = acc_1[1] + part_1[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_1[0] = acc_1[0] + part_1[0];
                acc_1[1] = acc_1[1] + part_1[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_1[0] = acc_1[0] + part_1[0];
                acc_1[1] = acc_1[1] + part_1[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_1[0] = acc_1[0] + part_1[0];
                acc_1[1] = acc_1[1] + part_1[1];
                __half* out_1 = C + ((long long)(tok0 + 2) * (long long)N + col);
                int live_1 = M - (tok0 + 2);
                __half h_2 = (__half)acc_1[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 0)), "h"(__half_as_ushort(h_2)), "r"((unsigned int)(0 < live_1)) : "memory");
                __half h_3 = (__half)acc_1[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + N)), "h"(__half_as_ushort(h_3)), "r"((unsigned int)(1 < live_1)) : "memory");
            }
            if (rank == 2) {
                float own_2[16];
                tmem_ld_x16(&own_2[0], lane_addr + 4);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_2[16];
                float part_2[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_2[0] = part_2[0];
                acc_2[1] = part_2[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_2[0] = acc_2[0] + part_2[0];
                acc_2[1] = acc_2[1] + part_2[1];
                acc_2[0] = acc_2[0] + own_2[0];
                acc_2[1] = acc_2[1] + own_2[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_2[0] = acc_2[0] + part_2[0];
                acc_2[1] = acc_2[1] + part_2[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_2[0] = acc_2[0] + part_2[0];
                acc_2[1] = acc_2[1] + part_2[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_2[0] = acc_2[0] + part_2[0];
                acc_2[1] = acc_2[1] + part_2[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_2[0] = acc_2[0] + part_2[0];
                acc_2[1] = acc_2[1] + part_2[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_2[0] = acc_2[0] + part_2[0];
                acc_2[1] = acc_2[1] + part_2[1];
                __half* out_2 = C + ((long long)(tok0 + 4) * (long long)N + col);
                int live_2 = M - (tok0 + 4);
                __half h_4 = (__half)acc_2[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 0)), "h"(__half_as_ushort(h_4)), "r"((unsigned int)(0 < live_2)) : "memory");
                __half h_5 = (__half)acc_2[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + N)), "h"(__half_as_ushort(h_5)), "r"((unsigned int)(1 < live_2)) : "memory");
            }
            if (rank == 3) {
                float own_3[16];
                tmem_ld_x16(&own_3[0], lane_addr + 6);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_3[16];
                float part_3[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_3[0] = part_3[0];
                acc_3[1] = part_3[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_3[0] = acc_3[0] + part_3[0];
                acc_3[1] = acc_3[1] + part_3[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_3[0] = acc_3[0] + part_3[0];
                acc_3[1] = acc_3[1] + part_3[1];
                acc_3[0] = acc_3[0] + own_3[0];
                acc_3[1] = acc_3[1] + own_3[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_3[0] = acc_3[0] + part_3[0];
                acc_3[1] = acc_3[1] + part_3[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_3[0] = acc_3[0] + part_3[0];
                acc_3[1] = acc_3[1] + part_3[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_3[0] = acc_3[0] + part_3[0];
                acc_3[1] = acc_3[1] + part_3[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_3[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_3[0] = acc_3[0] + part_3[0];
                acc_3[1] = acc_3[1] + part_3[1];
                __half* out_3 = C + ((long long)(tok0 + 6) * (long long)N + col);
                int live_3 = M - (tok0 + 6);
                __half h_6 = (__half)acc_3[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + 0)), "h"(__half_as_ushort(h_6)), "r"((unsigned int)(0 < live_3)) : "memory");
                __half h_7 = (__half)acc_3[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_3 + N)), "h"(__half_as_ushort(h_7)), "r"((unsigned int)(1 < live_3)) : "memory");
            }
            if (rank == 4) {
                float own_4[16];
                tmem_ld_x16(&own_4[0], lane_addr + 8);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_4[16];
                float part_4[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_4[0] = part_4[0];
                acc_4[1] = part_4[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_4[0] = acc_4[0] + part_4[0];
                acc_4[1] = acc_4[1] + part_4[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_4[0] = acc_4[0] + part_4[0];
                acc_4[1] = acc_4[1] + part_4[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_4[0] = acc_4[0] + part_4[0];
                acc_4[1] = acc_4[1] + part_4[1];
                acc_4[0] = acc_4[0] + own_4[0];
                acc_4[1] = acc_4[1] + own_4[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_4[0] = acc_4[0] + part_4[0];
                acc_4[1] = acc_4[1] + part_4[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_4[0] = acc_4[0] + part_4[0];
                acc_4[1] = acc_4[1] + part_4[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_4[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_4[0] = acc_4[0] + part_4[0];
                acc_4[1] = acc_4[1] + part_4[1];
                __half* out_4 = C + ((long long)(tok0 + 8) * (long long)N + col);
                int live_4 = M - (tok0 + 8);
                __half h_8 = (__half)acc_4[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_4 + 0)), "h"(__half_as_ushort(h_8)), "r"((unsigned int)(0 < live_4)) : "memory");
                __half h_9 = (__half)acc_4[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_4 + N)), "h"(__half_as_ushort(h_9)), "r"((unsigned int)(1 < live_4)) : "memory");
            }
            if (rank == 5) {
                float own_5[16];
                tmem_ld_x16(&own_5[0], lane_addr + 10);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_5[16];
                float part_5[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_5[0] = part_5[0];
                acc_5[1] = part_5[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_5[0] = acc_5[0] + part_5[0];
                acc_5[1] = acc_5[1] + part_5[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_5[0] = acc_5[0] + part_5[0];
                acc_5[1] = acc_5[1] + part_5[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_5[0] = acc_5[0] + part_5[0];
                acc_5[1] = acc_5[1] + part_5[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_5[0] = acc_5[0] + part_5[0];
                acc_5[1] = acc_5[1] + part_5[1];
                acc_5[0] = acc_5[0] + own_5[0];
                acc_5[1] = acc_5[1] + own_5[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_5[0] = acc_5[0] + part_5[0];
                acc_5[1] = acc_5[1] + part_5[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_5[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_5[0] = acc_5[0] + part_5[0];
                acc_5[1] = acc_5[1] + part_5[1];
                __half* out_5 = C + ((long long)(tok0 + 10) * (long long)N + col);
                int live_5 = M - (tok0 + 10);
                __half h_10 = (__half)acc_5[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_5 + 0)), "h"(__half_as_ushort(h_10)), "r"((unsigned int)(0 < live_5)) : "memory");
                __half h_11 = (__half)acc_5[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_5 + N)), "h"(__half_as_ushort(h_11)), "r"((unsigned int)(1 < live_5)) : "memory");
            }
            if (rank == 6) {
                float own_6[16];
                tmem_ld_x16(&own_6[0], lane_addr + 12);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_6[16];
                float part_6[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_6[0] = part_6[0];
                acc_6[1] = part_6[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_6[0] = acc_6[0] + part_6[0];
                acc_6[1] = acc_6[1] + part_6[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_6[0] = acc_6[0] + part_6[0];
                acc_6[1] = acc_6[1] + part_6[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_6[0] = acc_6[0] + part_6[0];
                acc_6[1] = acc_6[1] + part_6[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_6[0] = acc_6[0] + part_6[0];
                acc_6[1] = acc_6[1] + part_6[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_6[0] = acc_6[0] + part_6[0];
                acc_6[1] = acc_6[1] + part_6[1];
                acc_6[0] = acc_6[0] + own_6[0];
                acc_6[1] = acc_6[1] + own_6[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_6[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_6[0] = acc_6[0] + part_6[0];
                acc_6[1] = acc_6[1] + part_6[1];
                __half* out_6 = C + ((long long)(tok0 + 12) * (long long)N + col);
                int live_6 = M - (tok0 + 12);
                __half h_12 = (__half)acc_6[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_6 + 0)), "h"(__half_as_ushort(h_12)), "r"((unsigned int)(0 < live_6)) : "memory");
                __half h_13 = (__half)acc_6[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_6 + N)), "h"(__half_as_ushort(h_13)), "r"((unsigned int)(1 < live_6)) : "memory");
            }
            if (rank == 7) {
                float own_7[16];
                tmem_ld_x16(&own_7[0], lane_addr + 14);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                float acc_7[16];
                float part_7[2];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(row * 8)));
                acc_7[0] = part_7[0];
                acc_7[1] = part_7[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(1024 + row * 8)));
                acc_7[0] = acc_7[0] + part_7[0];
                acc_7[1] = acc_7[1] + part_7[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(2048 + row * 8)));
                acc_7[0] = acc_7[0] + part_7[0];
                acc_7[1] = acc_7[1] + part_7[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(3072 + row * 8)));
                acc_7[0] = acc_7[0] + part_7[0];
                acc_7[1] = acc_7[1] + part_7[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(4096 + row * 8)));
                acc_7[0] = acc_7[0] + part_7[0];
                acc_7[1] = acc_7[1] + part_7[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(5120 + row * 8)));
                acc_7[0] = acc_7[0] + part_7[0];
                acc_7[1] = acc_7[1] + part_7[1];
                asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&part_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_7[(0) + 1]))
                    : "r"(sm_red_addr + (unsigned int)(6144 + row * 8)));
                acc_7[0] = acc_7[0] + part_7[0];
                acc_7[1] = acc_7[1] + part_7[1];
                acc_7[0] = acc_7[0] + own_7[0];
                acc_7[1] = acc_7[1] + own_7[1];
                __half* out_7 = C + ((long long)(tok0 + 14) * (long long)N + col);
                int live_7 = M - (tok0 + 14);
                __half h_14 = (__half)acc_7[0];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_7 + 0)), "h"(__half_as_ushort(h_14)), "r"((unsigned int)(0 < live_7)) : "memory");
                __half h_15 = (__half)acc_7[1];
                asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_7 + N)), "h"(__half_as_ushort(h_15)), "r"((unsigned int)(1 < live_7)) : "memory");
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            if (epi_warp == 0) {
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(0), "r"(512));
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 4) {
        { // mma_main
            unsigned int stage = 0;
            int k_tiles = K / 128;
            int rank_1 = cta_rank;
            int _tmem_alloc_hold = smem + 128;
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_alloc_hold), "r"(512) : "memory");
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
            unsigned int _phase_full = 0;
            #pragma unroll 1
            for (int kt = rank_1 * k_tiles / 8; kt < (rank_1 + 1) * k_tiles / 8; kt++) {
                mbarrier_wait(full_addr + (stage) * 8, _phase_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int w_lo = make_warp_uniform((((sm_w_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                int t_lo = make_warp_uniform((((sm_t_addr) >> 4) & 0x7FFF) + (stage) * 128);
                uint32_t _elected_0 = elect_sync();
                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 671350928;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "}\n"
                    :: "r"(w_lo), "r"(t_lo), "r"(accum), "r"(((kt == rank_1 * k_tiles / 8) ? 0 : 1)), "r"(_elected_0) : "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 671350928;\n\t"
                    "add.u32 alo, %0, 4;\n\t"
                    "add.u32 blo, %1, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%2], da, db, id, p0;\n\t"
                    "}\n"
                    :: "r"(w_lo), "r"(t_lo), "r"(accum), "r"(1), "r"(_elected_0) : "memory");
                tcgen05_commit_leader(empty_addr + (stage) * 8, _elected_0);
                stage += 1;
                if (stage == 7) { stage = 0; _phase_full ^= 1; }
            }
            elect_commit(acc_full_addr);
        }
    }
    // ---- Role: load ----
    if (warp == 5) {
        { // load_main
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B))) : "memory");
            unsigned int stage_1 = 0;
            int k_tiles_1 = K / 128;
            int rank_2 = cta_rank;
            int w_row = make_warp_uniform((int)blockIdx.y * 128);
            int t_row = make_warp_uniform((int)blockIdx.z * 16);
            unsigned int _phase_empty = 1;
            #pragma unroll 1
            for (int kt_1 = rank_2 * k_tiles_1 / 8; kt_1 < (rank_2 + 1) * k_tiles_1 / 8; kt_1++) {
                mbarrier_wait(empty_addr + (stage_1) * 8, _phase_empty);
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(full_addr + (stage_1) * 8, 18432);
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                        " [%0], [%1, {%2, %3}], [%4], %5;"
                        :: "r"(sm_w_addr + stage_1 * 16384), "l"((&B)), "r"(kt_1 * 128), "r"(w_row),
                           "r"(full_addr + (stage_1) * 8), "l"(0x12F0000000000000ULL) : "memory");
                    tma_2d_gmem2smem(sm_t_addr + stage_1 * 2048, (&A), kt_1 * 128, t_row, full_addr + (stage_1) * 8);
                }
                stage_1 += 1;
                if (stage_1 == 7) { stage_1 = 0; _phase_empty ^= 1; }
            }
        }
    }

    // Cleanup
}

} // extern "C"
