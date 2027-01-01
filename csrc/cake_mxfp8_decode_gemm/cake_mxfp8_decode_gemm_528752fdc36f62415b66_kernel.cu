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

template <typename T, int N>
struct CakeParamArray {
    T v[N];
    __device__ __forceinline__ const T& operator[](int i) const { return v[i]; }
};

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

__global__ __launch_bounds__(320, LAUNCH_MIN_BLOCKS) __cluster_dims__(6,1,1) void
kernel_cake_mxfp8_decode_gemm_528752fdc36f62415b66(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap SFA, __half* __restrict__ C, int M, int N, int K, int N0, const __grid_constant__ CUtensorMap B0, const __grid_constant__ CUtensorMap SFB0, int* __restrict__ counters0, const __grid_constant__ CUtensorMap B1, const __grid_constant__ CUtensorMap SFB1, int* __restrict__ counters1, const CakeParamArray<int, 256> sm_table)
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
    #define empty_addr (mbar_base + 136)
    #define acc_full_addr (mbar_base + 272)
    #define red_bar_addr (mbar_base + 280)
    #define tmem_dealloc_addr (mbar_base + 288)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 6;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 6;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 296);
    uint8_t* sm_w = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sm_w_addr = smem + 1024;
    uint8_t* sm_t = reinterpret_cast<uint8_t*>(smem_raw + 279552);
    const int sm_t_addr = smem + 279552;
    uint8_t* _sm_sfw = reinterpret_cast<uint8_t*>(smem_raw + 296960);
    const int sm_sfw_addr = smem + 296960;
    uint8_t* _sm_sft = reinterpret_cast<uint8_t*>(smem_raw + 305664);
    const int sm_sft_addr = smem + 305664;
    float* sm_rv = reinterpret_cast<float*>(smem_raw + 314368);
    const int sm_rv_addr = smem + 314368;
    int* words = reinterpret_cast<int*>(smem_raw + 322560);
    const int words_addr = smem + 322560;

    // Kernel setup ops
    int t_blocks = (M + 16 - 1) / 16;
    int w_blocks0 = N0 / 256;
    int w_blocks1 = (N - N0) / 256;

    // Mbarrier init (37 barriers at smem_raw[0..296))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'ring' ---
            // full: 17 barriers, init_count=1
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
            // empty: 17 barriers, init_count=1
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
            mbarrier_init(smem + 224, 1);
            mbarrier_init(smem + 232, 1);
            mbarrier_init(smem + 240, 1);
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            mbarrier_init(smem + 264, 1);
            // acc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 272, 1);
            // red_bar: 1 barriers, init_count=1
            mbarrier_init(smem + 280, 1);
            // tmem_dealloc: 1 barriers, init_count=1
            mbarrier_init(smem + 288, 1);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    if (cta_rank == 0) {
        if (tid == 288) {
            uint32_t _read_special_reg_0;
            asm volatile("mov.u32 %0, %%smid;" : "=r"(_read_special_reg_0));
            int sm = (int)_read_special_reg_0;
            int entry = sm_table[sm];
            uint32_t _read_special_reg_1;
            asm("mov.u32 %0, %%locality_domain_id;" : "=r"(_read_special_reg_1));
            int hw_die = (int)_read_special_reg_1;
            int table_die = entry >> 20 & 15;
            int die_xor = table_die ^ hw_die;
            int home = table_die;
            int* own = ((home == 1) ? (counters1) : (counters0));
            int ticket = atomicAdd(own, 1);
            int got_die = home;
            int got = ticket;
            if (home == 0) {
                if (got >= w_blocks0 * t_blocks) {
                    got_die = 1;
                    int _atomic_fetch_add_2 = atomicAdd(counters1, 1);
                    got = _atomic_fetch_add_2;
                    if (got >= w_blocks1 * t_blocks) {
                        got = -1;
                    }
                }
            } else if (got >= w_blocks1 * t_blocks) {
                got_die = 0;
                int _atomic_fetch_add_3 = atomicAdd(counters0, 1);
                got = _atomic_fetch_add_3;
                if (got >= w_blocks0 * t_blocks) {
                    got = -1;
                }
            }
            if (got < 0) {
                got_die = ((w_blocks0 > 0) ? 0 : 1);
                got = 0;
            }
            words[0] = got_die;
            words[1] = got;
            asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
        }
    }
    // Paired allocation requires a live peer. Publish both allocations
    // before any role can consume or deallocate the pair's TMEM.
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 8) {
        int _tmem_alloc_hold = smem + 296;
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
            if (warp == 0) {
                if (split == 0) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(4096)) : "memory");
                    }
                }
                if (split == 1) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(4096)) : "memory");
                    }
                }
                if (split == 2) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cta.b64 _, [%0], %1;"
                            :: "r"(red_bar_addr), "r"((uint32_t)(8192)) : "memory");
                    }
                }
            }
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            asm volatile("barrier.sync 2, 288;" ::: "memory");
            int e_die = words[2];
            int e_item = words[3];
            int e_blocks = ((e_die == 1) ? w_blocks1 : w_blocks0);
            int e_t = e_item / e_blocks;
            long long col = (long long)(N0 * e_die + (e_item - e_t * e_blocks) * 256 + v_e * 128 + row);
            int tok0 = e_t * 16;
            mbarrier_wait_cluster_hint(acc_full_addr, 0, 10000000);
            asm volatile("tcgen05.fence::after_thread_sync;");
            unsigned int lane_addr = taddr + (unsigned int)(epi_warp * 32 << 16);
            if (half == 0) {
                float vals_0[16];
                tmem_ld_x16(&vals_0[0], lane_addr + 0);
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                if (split != 0) {
                    int sender_0 = ((split > 0) ? split - 1 : split);
                    uint32_t dst_0;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_0) : "r"(sm_rv_addr + (unsigned int)(sender_0 * 4096 + row * 16)), "r"(v_e));
                    uint32_t _mbar_peer_0;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_0) : "r"(red_bar_addr), "r"(v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_0), "r"(__float_as_uint(vals_0[0])), "r"(__float_as_uint(vals_0[1])), "r"(__float_as_uint(vals_0[2])), "r"(__float_as_uint(vals_0[3])), "r"(_mbar_peer_0) : "memory");
                }
                if (split != 1) {
                    int sender_1 = ((split > 1) ? split - 1 : split);
                    uint32_t dst_1;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_1) : "r"(sm_rv_addr + (unsigned int)(sender_1 * 4096 + row * 16)), "r"(2 + v_e));
                    uint32_t _mbar_peer_1;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_1) : "r"(red_bar_addr), "r"(2 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_1), "r"(__float_as_uint(vals_0[4])), "r"(__float_as_uint(vals_0[5])), "r"(__float_as_uint(vals_0[6])), "r"(__float_as_uint(vals_0[7])), "r"(_mbar_peer_1) : "memory");
                }
                if (split != 2) {
                    int sender_2 = ((split > 2) ? split - 1 : split);
                    uint32_t dst_2;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_2) : "r"(sm_rv_addr + (unsigned int)(sender_2 * 4096 + row * 16)), "r"(4 + v_e));
                    uint32_t _mbar_peer_2;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_2) : "r"(red_bar_addr), "r"(4 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_2), "r"(__float_as_uint(vals_0[8])), "r"(__float_as_uint(vals_0[9])), "r"(__float_as_uint(vals_0[10])), "r"(__float_as_uint(vals_0[11])), "r"(_mbar_peer_2) : "memory");
                }
                if (split != 2) {
                    int sender_3 = ((split > 2) ? split - 1 : split);
                    uint32_t dst_3;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(dst_3) : "r"(sm_rv_addr + (unsigned int)(sender_3 * 4096 + (128 + row) * 16)), "r"(4 + v_e));
                    uint32_t _mbar_peer_3;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_3) : "r"(red_bar_addr), "r"(4 + v_e));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(dst_3), "r"(__float_as_uint(vals_0[12])), "r"(__float_as_uint(vals_0[13])), "r"(__float_as_uint(vals_0[14])), "r"(__float_as_uint(vals_0[15])), "r"(_mbar_peer_3) : "memory");
                }
            } else {
                if (split == 0) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_0[16];
                    tmem_ld_x16(&own_0[0], lane_addr + 0);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_0[16];
                    float part_0[4];
                    acc_0[0] = own_0[0];
                    acc_0[1] = own_0[1];
                    acc_0[2] = own_0[2];
                    acc_0[3] = own_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(row * 16)));
                    acc_0[0] = acc_0[0] + part_0[0];
                    acc_0[1] = acc_0[1] + part_0[1];
                    acc_0[2] = acc_0[2] + part_0[2];
                    acc_0[3] = acc_0[3] + part_0[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_0[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(4096 + row * 16)));
                    acc_0[0] = acc_0[0] + part_0[0];
                    acc_0[1] = acc_0[1] + part_0[1];
                    acc_0[2] = acc_0[2] + part_0[2];
                    acc_0[3] = acc_0[3] + part_0[3];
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
                }
                if (split == 1) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_1[16];
                    tmem_ld_x16(&own_1[0], lane_addr + 4);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_1[16];
                    float part_1[4];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(row * 16)));
                    acc_1[0] = part_1[0];
                    acc_1[1] = part_1[1];
                    acc_1[2] = part_1[2];
                    acc_1[3] = part_1[3];
                    acc_1[0] = acc_1[0] + own_1[0];
                    acc_1[1] = acc_1[1] + own_1[1];
                    acc_1[2] = acc_1[2] + own_1[2];
                    acc_1[3] = acc_1[3] + own_1[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_1[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(4096 + row * 16)));
                    acc_1[0] = acc_1[0] + part_1[0];
                    acc_1[1] = acc_1[1] + part_1[1];
                    acc_1[2] = acc_1[2] + part_1[2];
                    acc_1[3] = acc_1[3] + part_1[3];
                    __half* out_1 = C + ((long long)(tok0 + 4) * (long long)N + col);
                    int live_1 = M - (tok0 + 4);
                    __half h_4 = (__half)acc_1[0];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 0)), "h"(__half_as_ushort(h_4)), "r"((unsigned int)(0 < live_1)) : "memory");
                    __half h_5 = (__half)acc_1[1];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + N)), "h"(__half_as_ushort(h_5)), "r"((unsigned int)(1 < live_1)) : "memory");
                    __half h_6 = (__half)acc_1[2];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 2 * N)), "h"(__half_as_ushort(h_6)), "r"((unsigned int)(2 < live_1)) : "memory");
                    __half h_7 = (__half)acc_1[3];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_1 + 3 * N)), "h"(__half_as_ushort(h_7)), "r"((unsigned int)(3 < live_1)) : "memory");
                }
                if (split == 2) {
                    mbarrier_wait_cluster_hint(red_bar_addr, 0, 10000000);
                    float own_2[16];
                    tmem_ld_x16(&own_2[0], lane_addr + 8);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    float acc_2[16];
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
                        : "r"(sm_rv_addr + (unsigned int)(4096 + row * 16)));
                    acc_2[0] = acc_2[0] + part_2[0];
                    acc_2[1] = acc_2[1] + part_2[1];
                    acc_2[2] = acc_2[2] + part_2[2];
                    acc_2[3] = acc_2[3] + part_2[3];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&part_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&part_2[(0) + 3]))
                        : "r"(sm_rv_addr + (unsigned int)(4096 + (128 + row) * 16)));
                    acc_2[4] = acc_2[4] + part_2[0];
                    acc_2[5] = acc_2[5] + part_2[1];
                    acc_2[6] = acc_2[6] + part_2[2];
                    acc_2[7] = acc_2[7] + part_2[3];
                    acc_2[0] = acc_2[0] + own_2[0];
                    acc_2[1] = acc_2[1] + own_2[1];
                    acc_2[2] = acc_2[2] + own_2[2];
                    acc_2[3] = acc_2[3] + own_2[3];
                    acc_2[4] = acc_2[4] + own_2[4];
                    acc_2[5] = acc_2[5] + own_2[5];
                    acc_2[6] = acc_2[6] + own_2[6];
                    acc_2[7] = acc_2[7] + own_2[7];
                    __half* out_2 = C + ((long long)(tok0 + 8) * (long long)N + col);
                    int live_2 = M - (tok0 + 8);
                    __half h_8 = (__half)acc_2[0];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 0)), "h"(__half_as_ushort(h_8)), "r"((unsigned int)(0 < live_2)) : "memory");
                    __half h_9 = (__half)acc_2[1];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + N)), "h"(__half_as_ushort(h_9)), "r"((unsigned int)(1 < live_2)) : "memory");
                    __half h_10 = (__half)acc_2[2];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 2 * N)), "h"(__half_as_ushort(h_10)), "r"((unsigned int)(2 < live_2)) : "memory");
                    __half h_11 = (__half)acc_2[3];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 3 * N)), "h"(__half_as_ushort(h_11)), "r"((unsigned int)(3 < live_2)) : "memory");
                    __half h_12 = (__half)acc_2[4];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 4 * N)), "h"(__half_as_ushort(h_12)), "r"((unsigned int)(4 < live_2)) : "memory");
                    __half h_13 = (__half)acc_2[5];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 5 * N)), "h"(__half_as_ushort(h_13)), "r"((unsigned int)(5 < live_2)) : "memory");
                    __half h_14 = (__half)acc_2[6];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 6 * N)), "h"(__half_as_ushort(h_14)), "r"((unsigned int)(6 < live_2)) : "memory");
                    __half h_15 = (__half)acc_2[7];
                    asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.b16 [%0], %1; }" :: "l"(reinterpret_cast<uint64_t>(out_2 + 7 * N)), "h"(__half_as_ushort(h_15)), "r"((unsigned int)(7 < live_2)) : "memory");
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
                for (int kt = split_1 * k_tiles / 3; kt < (split_1 + 1) * k_tiles / 3; kt++) {
                    mbarrier_wait_cluster_hint(full_addr + (stage) * 8, _phase_full, 10000000);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    uint32_t _elected_0 = elect_sync();
                    tcgen05_cp_32x128b_warpx4_cta2_leader(sfw, make_sf_cp_desc_lo_sbo128((((sm_sfw_addr) >> 4) + (stage) * 32)), _elected_0);
                    tcgen05_cp_32x128b_warpx4_cta2_leader(sft, make_sf_cp_desc_lo_sbo128((((sm_sft_addr) >> 4) + (stage) * 32)), _elected_0);
                    int w_lo_0 = make_warp_uniform((((sm_w_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                    int t_lo_0 = make_warp_uniform((((sm_t_addr) >> 4) & 0x7FFF) + (stage) * 64);
                    if (elect_sync()) {
                        {
                            uint64_t a_desc = ((uint64_t)w_lo_0) | ((uint64_t)0x40004040 << 32);
                            uint64_t b_desc = ((uint64_t)t_lo_0) | ((uint64_t)0x40004040 << 32);

                            tcgen05_mma_mxf8f6f4_bs_k64_cta2(accum, a_desc + 0, b_desc + 0,
                                0x90840000U, (int)((sfw + 0 + 0)), (int)((sft + 0 + 0)), ((kt == split_1 * k_tiles / 3) ? 0 : 1));
                            tcgen05_mma_mxf8f6f4_bs_k64_cta2(accum, a_desc + 4, b_desc + 4,
                                0xd0840020U, (int)((sfw + 0 + 0) | 0x80000000), (int)((sft + 0 + 0) | 0x80000000), 1);
                        }
                    }
                    elect_commit_cg2_multicast(empty_addr + (stage) * 8, (uint16_t)(3 << cta_rank / 2 * 2));
                    stage += 1;
                    if (stage == 17) { stage = 0; _phase_full ^= 1; }
                }
                elect_commit_cg2_multicast(acc_full_addr, (uint16_t)(3 << cta_rank / 2 * 2));
            }
        }
    }
    // ---- Role: load ----
    if (warp == 9) {
        { // load_main
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B0))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&SFA))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&SFB0))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B1))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&SFB1))) : "memory");
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            unsigned int stage_1 = 0;
            int v = cta_rank & 1;
            int claim[2];
            uint32_t _cluster_mapa_0;
            asm volatile(
                "mapa.shared::cluster.u32 %0, %1, %2;"
                : "=r"(_cluster_mapa_0) : "r"(words_addr), "r"(0));
            asm volatile("ld.shared::cluster.v2.b32 {%0,%1}, [%2];"
                : "=r"(*reinterpret_cast<uint32_t*>(&claim[0])), "=r"(*reinterpret_cast<uint32_t*>(&claim[(0) + 1]))
                : "r"(_cluster_mapa_0));
            int item_die = make_warp_uniform(claim[0]);
            int item = make_warp_uniform(claim[1]);
            if (elect_sync()) {
                words[2] = item_die;
                words[3] = item;
            }
            asm volatile("barrier.arrive 2, 288;" ::: "memory");
            int w_blocks = ((item_die == 1) ? w_blocks1 : w_blocks0);
            int t_idx = item / w_blocks;
            int w_blk = make_warp_uniform((item - t_idx * w_blocks) * 2 + v);
            int t_row = make_warp_uniform(t_idx * 16 + v * 8);
            int t_blk = make_warp_uniform(t_idx * 16 / 128);
            int k_tiles_1 = K / 128;
            int split_2 = cta_rank / 2;
            unsigned int _phase_empty = 1;
            if (item_die == 0) {
                #pragma unroll 1
                for (int kt_1 = split_2 * k_tiles_1 / 3; kt_1 < (split_2 + 1) * k_tiles_1 / 3; kt_1++) {
                    mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                    if (elect_sync()) {
                        if (v == 0) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((full_addr + (stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(36864)) : "memory");
                        }
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(sm_w_addr + stage_1 * 16384), "l"((&B0)), "r"(kt_1 * 128), "r"(w_blk * 128),
                               "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(sm_sfw_addr + stage_1 * 512), "l"((&SFB0)), "r"(0), "r"(kt_1), "r"(w_blk),
                               "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        tma_2d_gmem2smem_cta2(sm_t_addr + stage_1 * 1024, (&A), kt_1 * 128, t_row, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                        tma_4d_gmem2smem_cta2(sm_sft_addr + stage_1 * 512, (&SFA), 0, t_blk, kt_1, 0, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                    }
                    stage_1 += 1;
                    if (stage_1 == 17) { stage_1 = 0; _phase_empty ^= 1; }
                }
            } else {
                #pragma unroll 1
                for (int kt_2 = split_2 * k_tiles_1 / 3; kt_2 < (split_2 + 1) * k_tiles_1 / 3; kt_2++) {
                    mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                    if (elect_sync()) {
                        if (v == 0) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((full_addr + (stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(36864)) : "memory");
                        }
                        asm volatile(
                            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            " [%0], [%1, {%2, %3}], [%4], %5;"
                            :: "r"(sm_w_addr + stage_1 * 16384), "l"((&B1)), "r"(kt_2 * 128), "r"(w_blk * 128),
                               "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4}], [%5], %6;"
                            :: "r"(sm_sfw_addr + stage_1 * 512), "l"((&SFB1)), "r"(0), "r"(kt_2), "r"(w_blk),
                               "r"(((full_addr + (stage_1) * 8) & 0xFEFFFFFF)), "l"(0x12F0000000000000ULL) : "memory");
                        tma_2d_gmem2smem_cta2(sm_t_addr + stage_1 * 1024, (&A), kt_2 * 128, t_row, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                        tma_4d_gmem2smem_cta2(sm_sft_addr + stage_1 * 512, (&SFA), 0, t_blk, kt_2, 0, ((full_addr + (stage_1) * 8) & 0xFEFFFFFF));
                    }
                    stage_1 += 1;
                    if (stage_1 == 17) { stage_1 = 0; _phase_empty ^= 1; }
                }
            }
            if (cta_rank == 0) {
                if (lane == 0) {
                    __threadfence();
                    int retired = atomicAdd(counters0 + 1, 1);
                    if (retired == (int)gridDim.y - 1) {
                        __threadfence();
                        counters0[0] = 0;
                        counters0[1] = 0;
                        counters1[0] = 0;
                    }
                }
            }
            #pragma unroll 1
            for (int _s = 0; _s < 17; _s++) {
                mbarrier_wait_cluster_hint(empty_addr + (stage_1) * 8, _phase_empty, 10000000);
                stage_1 += 1;
                if (stage_1 == 17) { stage_1 = 0; _phase_empty ^= 1; }
            }
        }
    }

    // Cleanup
}

} // extern "C"
