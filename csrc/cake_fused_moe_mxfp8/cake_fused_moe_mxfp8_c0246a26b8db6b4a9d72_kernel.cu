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




__device__ __forceinline__ void tcgen05_mma_mxf8_bs_elect(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader, p;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "@leader tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
        " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr),
           "r"(enable_input_d));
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


__device__ __forceinline__ float approx_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}


__device__ __forceinline__ float approx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}



// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)


__device__ __forceinline__ void elect_commit2(int mbar_addr0, int mbar_addr1) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%0];\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
        ".shared::cluster.b64 [%1];\n\t"
        "}\n"
        :: "r"(mbar_addr0), "r"(mbar_addr1) : "memory");
}








__device__ __forceinline__ void tma_gather4_gmem2smem(
    int dst, const void *tmap_ptr,
    int col_idx, int row0, int row1, int row2, int row3,
    int mbar_addr) {
    // Non-multicast, single-CTA gather4 in the .shared::cta window (the
    // cuda::ptx form): the destination and the barrier are the executing
    // CTA's. A CTA pair's gather takes the .shared::cluster window
    // (tma_gather4_gmem2smem_cta2), its barrier being the pair leader's.
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
        :: "r"(dst), "l"(tmap_ptr), "r"(col_idx),
           "r"(row0), "r"(row1), "r"(row2), "r"(row3),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_store_4d(
    const void *tmap, int x, int y, int z, int w, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3, %4}], [%5];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(w), "r"(smem_addr) : "memory");
}






__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}


__device__ __forceinline__ float mul_f32_rn_ftz(float a, float b) {
    float r;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_cake_fused_moe_mxfp8_c0246a26b8db6b4a9d72(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap SFA, uint8_t* __restrict__ SFB, const __grid_constant__ CUtensorMap C, uint8_t* __restrict__ SFC, int* __restrict__ route_map, int* __restrict__ tile_expert, int* __restrict__ tile_mn_limit, int* __restrict__ num_non_exiting_ctas, float* __restrict__ clamp_limit, float* __restrict__ act_alpha, float* __restrict__ act_beta, int M_out, int K, int grid_m, int max_tiles, int K_tiles)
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
    #define a_full_addr (mbar_base + 0)
    #define b_full_addr (mbar_base + 24)
    #define sfa_full_addr (mbar_base + 48)
    #define sfb_full_addr (mbar_base + 72)
    #define sfa_free_addr (mbar_base + 96)
    #define sfb_free_addr (mbar_base + 120)
    #define tmem_sfa_full_addr (mbar_base + 144)
    #define tmem_sfb_full_addr (mbar_base + 168)
    #define k_done_addr (mbar_base + 192)
    #define mma_full_addr (mbar_base + 216)
    #define mma_free_addr (mbar_base + 232)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 1;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 1;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    uint8_t* smem_a = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_a_addr = smem + 1024;
    uint8_t* smem_b = reinterpret_cast<uint8_t*>(smem_raw + 197632);
    const int smem_b_addr = smem + 197632;
    uint8_t* epi_staging = reinterpret_cast<uint8_t*>(smem_raw + 209920);
    const int epi_staging_addr = smem + 209920;
    uint16_t* epi_pairs = reinterpret_cast<uint16_t*>(smem_raw + 209920);
    const int epi_pairs_addr = smem + 209920;
    float* amax_smem = reinterpret_cast<float*>(smem_raw + 210432);
    const int amax_smem_addr = smem + 210432;
    uint8_t* smem_sfa = reinterpret_cast<uint8_t*>(smem_raw + 210944);
    const int smem_sfa_addr = smem + 210944;
    uint8_t* smem_sfb = reinterpret_cast<uint8_t*>(smem_raw + 217088);
    const int smem_sfb_addr = smem + 217088;

    // Kernel setup ops
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&A))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&B))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&SFA))) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&C))) : "memory");
    unsigned int first_tile = (unsigned int)bid;
    unsigned int tile_step = (unsigned int)num_bids;
    unsigned int first_m = first_tile % (unsigned int)grid_m;
    unsigned int first_n = first_tile / (unsigned int)grid_m;
    unsigned int step_m = tile_step % (unsigned int)grid_m;
    unsigned int step_n = tile_step / (unsigned int)grid_m;
    if (warp == 0) {
        if (elect_sync()) {
            for (int prewait_k = 0; prewait_k < 2; prewait_k++) {
                asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];" :: "l"((uint64_t)((&A))), "r"((int)(0)), "r"((int)(first_m * 128)), "r"((int)(prewait_k * 4)), "r"((int)((int)first_n)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];" :: "l"((uint64_t)((&A))), "r"((int)(0)), "r"((int)(first_m * 128)), "r"((int)(prewait_k * 4 + 1)), "r"((int)((int)first_n)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];" :: "l"((uint64_t)((&A))), "r"((int)(0)), "r"((int)(first_m * 128)), "r"((int)(prewait_k * 4 + 2)), "r"((int)((int)first_n)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];" :: "l"((uint64_t)((&A))), "r"((int)(0)), "r"((int)(first_m * 128)), "r"((int)(prewait_k * 4 + 3)), "r"((int)((int)first_n)) : "memory");
            }
        }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    alignas(8) int vec[1];
    {
        uint32_t _scalar_bits_0;
        asm volatile("ld.global.b32 %0, [%1];"
            : "=r"(_scalar_bits_0) : "l"((const void*)(num_non_exiting_ctas + (0))) : "memory");
        vec[0] = (int32_t)_scalar_bits_0;
    }
    unsigned int num_live = (unsigned int)vec[0];
    unsigned int live_tiles = num_live * (unsigned int)grid_m;

    // Mbarrier init (31 barriers at smem_raw[0..248))

    if (warp == 0) {
        // --- pipeline 'k_pipe' ---
        // a_full: 3 barriers, init_count=1
        // b_full: 3 barriers, init_count=1
        // sfa_full: 3 barriers, init_count=1
        // sfb_full: 3 barriers, init_count=32
        // sfa_free: 3 barriers, init_count=1
        // sfb_free: 3 barriers, init_count=128
        // tmem_sfa_full: 3 barriers, init_count=1
        // tmem_sfb_full: 3 barriers, init_count=128
        // k_done: 3 barriers, init_count=1
        // --- pipeline 'mma_pipe' ---
        // mma_full: 2 barriers, init_count=1
        // mma_free: 2 barriers, init_count=4
        // Warp-cooperative initialization in physical record order.
        uint32_t _mbarrier_init_count_0_0 = 4;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(29), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(24), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(21), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(18), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(15), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(12), "r"((uint32_t)(32)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(9), "r"((uint32_t)(1)));
        if (lane < 31) {
            mbarrier_init(smem + 0 + lane * 8, _mbarrier_init_count_0_0);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }

    // TMEM alloc (128 columns, 88 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 248);
    if (warp == 0) {
        int _tmem_hold = smem + 248;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(128) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_accum = taddr;
    const unsigned int tmem_sfa = taddr + 16;
    const unsigned int tmem_sfb = taddr + 64;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");
    }

    // ---- Role: load_a ----
    if (warp == 11) {
        { // load_a_main
            unsigned int trips = 0;
            if (first_tile < live_tiles) {
                trips = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage = 0;
            unsigned int m_tile = first_m;
            unsigned int n_tile = first_n;
            unsigned int _phase_k_done = 1;
            #pragma unroll 1
            for (unsigned int _i = 0; _i < trips; _i++) {
                alignas(8) int vec_0[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_expert + (n_tile))) : "memory");
                    vec_0[0] = (int32_t)_scalar_bits_0;
                }
                int expert = vec_0[0];
                unsigned int next_idx = ((n_tile + 1) < ((unsigned int)max_tiles - 1) ? (n_tile + 1) : ((unsigned int)max_tiles - 1));
                alignas(8) int vec_1[1];
                {
                    uint32_t _scalar_bits_1;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_1) : "l"((const void*)(tile_expert + (next_idx))) : "memory");
                    vec_1[0] = (int32_t)_scalar_bits_1;
                }
                unsigned int _max_2 = ((n_tile) > (1) ? (n_tile) : (1));
                unsigned int prev_idx = _max_2 - 1;
                alignas(8) int vec_2[1];
                {
                    uint32_t _scalar_bits_3;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_3) : "l"((const void*)(tile_expert + (prev_idx))) : "memory");
                    vec_2[0] = (int32_t)_scalar_bits_3;
                }
                unsigned long long policy = 1364590687093260288ull;
                if (num_live > n_tile + 1) {
                    if (vec_1[0] == expert) {
                        policy = 1152921504606846976ull;
                    }
                }
                if (n_tile > 0) {
                    if (vec_2[0] == expert) {
                        policy = 1152921504606846976ull;
                    }
                }
                #pragma unroll 1
                for (int iter_k = 0; iter_k < K_tiles; iter_k++) {
                    mbarrier_wait(k_done_addr + (stage) * 8, _phase_k_done);
                    if (elect_sync()) {
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_a_addr + stage * 65536), "l"((&A)), "r"(0), "r"(m_tile * 128), "r"(iter_k * 4), "r"(expert),
                               "r"(a_full_addr + (stage) * 8), "l"(policy) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_a_addr + stage * 65536 + 16384), "l"((&A)), "r"(0), "r"(m_tile * 128), "r"(iter_k * 4 + 1), "r"(expert),
                               "r"(a_full_addr + (stage) * 8), "l"(policy) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_a_addr + stage * 65536 + 32768), "l"((&A)), "r"(0), "r"(m_tile * 128), "r"(iter_k * 4 + 2), "r"(expert),
                               "r"(a_full_addr + (stage) * 8), "l"(policy) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_a_addr + stage * 65536 + 49152), "l"((&A)), "r"(0), "r"(m_tile * 128), "r"(iter_k * 4 + 3), "r"(expert),
                               "r"(a_full_addr + (stage) * 8), "l"(policy) : "memory");
                        mbarrier_arrive_expect_tx(a_full_addr + (stage) * 8, 65536);
                    }
                    stage += 1;
                    if (stage == 3) { stage = 0; _phase_k_done ^= 1; }
                }
                unsigned int nm = m_tile + step_m;
                unsigned int nn = n_tile + step_n;
                if (nm >= (unsigned int)grid_m) {
                    nm = nm - (unsigned int)grid_m;
                    nn = nn + 1;
                }
                m_tile = nm;
                n_tile = nn;
            }
            #pragma unroll 1
            for (int _ = 0; _ < 3; _++) {
                mbarrier_wait(k_done_addr + (stage) * 8, _phase_k_done);
                stage += 1;
                if (stage == 3) { stage = 0; _phase_k_done ^= 1; }
            }
        }
    }
    // ---- Role: load_b ----
    if (warp >= 8 && warp <= 9) {
        { // load_b_main
            unsigned int trips_1 = 0;
            if (first_tile < live_tiles) {
                trips_1 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage_1 = 0;
            int warp_local = warp - 8;
            alignas(8) int routed[4];
            unsigned int m_tile_1 = first_m;
            unsigned int n_tile_1 = first_n;
            unsigned int _phase_k_done_1 = 1;
            #pragma unroll 1
            for (unsigned int i = 0; i < trips_1; i++) {
                if ((unsigned int)i + 1 == trips_1) {
                    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
                }
                int route_base = (int)(n_tile_1 * 8) + warp_local * 4;
                for (int row = 0; row < 4; row++) {
                    alignas(8) int vec_3[1];
                    {
                        uint32_t _scalar_bits_0;
                        asm volatile("ld.global.b32 %0, [%1];"
                            : "=r"(_scalar_bits_0) : "l"((const void*)(route_map + (route_base + row))) : "memory");
                        vec_3[0] = (int32_t)_scalar_bits_0;
                    }
                    routed[row] = vec_3[0];
                }
                #pragma unroll 1
                for (int iter_k_1 = 0; iter_k_1 < K_tiles; iter_k_1++) {
                    mbarrier_wait(k_done_addr + (stage_1) * 8, _phase_k_done_1);
                    if (elect_sync()) {
                        tma_gather4_gmem2smem(smem_b_addr + stage_1 * 4096 + (unsigned int)(warp_local * 512), (&B), iter_k_1 * 512, routed[0], routed[1], routed[2], routed[3], b_full_addr + (stage_1) * 8);
                        tma_gather4_gmem2smem(smem_b_addr + stage_1 * 4096 + 1024 + (unsigned int)(warp_local * 512), (&B), iter_k_1 * 512 + 128, routed[0], routed[1], routed[2], routed[3], b_full_addr + (stage_1) * 8);
                        tma_gather4_gmem2smem(smem_b_addr + stage_1 * 4096 + 2048 + (unsigned int)(warp_local * 512), (&B), iter_k_1 * 512 + 256, routed[0], routed[1], routed[2], routed[3], b_full_addr + (stage_1) * 8);
                        tma_gather4_gmem2smem(smem_b_addr + stage_1 * 4096 + 3072 + (unsigned int)(warp_local * 512), (&B), iter_k_1 * 512 + 384, routed[0], routed[1], routed[2], routed[3], b_full_addr + (stage_1) * 8);
                    }
                    if (warp == 8) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(b_full_addr + (stage_1) * 8, 4096);
                        }
                    }
                    stage_1 += 1;
                    if (stage_1 == 3) { stage_1 = 0; _phase_k_done_1 ^= 1; }
                }
                unsigned int nm_1 = m_tile_1 + step_m;
                unsigned int nn_1 = n_tile_1 + step_n;
                if (nm_1 >= (unsigned int)grid_m) {
                    nm_1 = nm_1 - (unsigned int)grid_m;
                    nn_1 = nn_1 + 1;
                }
                m_tile_1 = nm_1;
                n_tile_1 = nn_1;
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            #pragma unroll 1
            for (int __1 = 0; __1 < 3; __1++) {
                mbarrier_wait(k_done_addr + (stage_1) * 8, _phase_k_done_1);
                stage_1 += 1;
                if (stage_1 == 3) { stage_1 = 0; _phase_k_done_1 ^= 1; }
            }
        }
    }
    // ---- Role: load_sfa ----
    if (warp == 12) {
        { // load_sfa_main
            unsigned int trips_2 = 0;
            if (first_tile < live_tiles) {
                trips_2 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage_2 = 0;
            unsigned int m_tile_2 = first_m;
            unsigned int n_tile_2 = first_n;
            unsigned int _phase_sfa_free = 1;
            #pragma unroll 1
            for (unsigned int _i_1 = 0; _i_1 < trips_2; _i_1++) {
                alignas(8) int vec_4[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_expert + (n_tile_2))) : "memory");
                    vec_4[0] = (int32_t)_scalar_bits_0;
                }
                int expert_1 = vec_4[0];
                unsigned int next_idx_1 = ((n_tile_2 + 1) < ((unsigned int)max_tiles - 1) ? (n_tile_2 + 1) : ((unsigned int)max_tiles - 1));
                alignas(8) int vec_5[1];
                {
                    uint32_t _scalar_bits_1;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_1) : "l"((const void*)(tile_expert + (next_idx_1))) : "memory");
                    vec_5[0] = (int32_t)_scalar_bits_1;
                }
                unsigned int _max_2_1 = ((n_tile_2) > (1) ? (n_tile_2) : (1));
                unsigned int prev_idx_1 = _max_2_1 - 1;
                alignas(8) int vec_6[1];
                {
                    uint32_t _scalar_bits_3;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_3) : "l"((const void*)(tile_expert + (prev_idx_1))) : "memory");
                    vec_6[0] = (int32_t)_scalar_bits_3;
                }
                unsigned long long policy_1 = 1364590687093260288ull;
                if (num_live > n_tile_2 + 1) {
                    if (vec_5[0] == expert_1) {
                        policy_1 = 1152921504606846976ull;
                    }
                }
                if (n_tile_2 > 0) {
                    if (vec_6[0] == expert_1) {
                        policy_1 = 1152921504606846976ull;
                    }
                }
                unsigned int sf_tile = (unsigned int)(expert_1 * grid_m) + m_tile_2;
                #pragma unroll 1
                for (int iter_k_2 = 0; iter_k_2 < K_tiles; iter_k_2++) {
                    mbarrier_wait(sfa_free_addr + (stage_2) * 8, _phase_sfa_free);
                    if (elect_sync()) {
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_sfa_addr + stage_2 * 2048), "l"((&SFA)), "r"(0), "r"(0), "r"(iter_k_2 * 4), "r"(sf_tile),
                               "r"(sfa_full_addr + (stage_2) * 8), "l"(policy_1) : "memory");
                        mbarrier_arrive_expect_tx(sfa_full_addr + (stage_2) * 8, 2048);
                    }
                    stage_2 += 1;
                    if (stage_2 == 3) { stage_2 = 0; _phase_sfa_free ^= 1; }
                }
                unsigned int nm_2 = m_tile_2 + step_m;
                unsigned int nn_2 = n_tile_2 + step_n;
                if (nm_2 >= (unsigned int)grid_m) {
                    nm_2 = nm_2 - (unsigned int)grid_m;
                    nn_2 = nn_2 + 1;
                }
                m_tile_2 = nm_2;
                n_tile_2 = nn_2;
            }
            #pragma unroll 1
            for (int __2 = 0; __2 < 3; __2++) {
                mbarrier_wait(sfa_free_addr + (stage_2) * 8, _phase_sfa_free);
                stage_2 += 1;
                if (stage_2 == 3) { stage_2 = 0; _phase_sfa_free ^= 1; }
            }
        }
    }
    // ---- Role: load_sfb ----
    if (warp == 10) {
        { // load_sfb_main
            unsigned int trips_3 = 0;
            if (first_tile < live_tiles) {
                trips_3 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage_3 = 0;
            const int lane_0 = lane;
            int sf_stride = K / 32;
            int row_1 = lane_0 / 4;
            int k_group = lane_0 % 4;
            int dst_offset = (row_1 / 8 * 4 + k_group) * 32 + row_1 % 8 * 4;
            unsigned int m_tile_3 = first_m;
            unsigned int n_tile_3 = first_n;
            unsigned int _phase_sfb_free = 1;
            #pragma unroll 1
            for (unsigned int i_1 = 0; i_1 < trips_3; i_1++) {
                if ((unsigned int)i_1 + 1 == trips_3) {
                    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
                }
                alignas(8) int vec_7[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_mn_limit + (n_tile_3))) : "memory");
                    vec_7[0] = (int32_t)_scalar_bits_0;
                }
                int valid_rows = (int)vec_7[0] - (int)n_tile_3 * 8;
                alignas(8) int vec_8[1];
                {
                    uint32_t _scalar_bits_1;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_1) : "l"((const void*)(route_map + (n_tile_3 * 8 + (unsigned int)row_1))) : "memory");
                    vec_8[0] = (int32_t)_scalar_bits_1;
                }
                int routed_1 = vec_8[0];
                #pragma unroll 1
                for (int iter_k_3 = 0; iter_k_3 < K_tiles; iter_k_3++) {
                    mbarrier_wait(sfb_free_addr + (stage_3) * 8, _phase_sfb_free);
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p;\n\t"
                        "setp.ne.b32 p, %0, 0;\n\t"
                        "@p cp.async.ca.shared::cta.global [%1], [%2], 4;\n\t"
                        "}"
                        :: "r"((row_1 < valid_rows) ? 1 : 0), "r"(smem_sfb_addr + stage_3 * 128 + (unsigned int)dst_offset), "l"(SFB + (routed_1 * sf_stride + iter_k_3 * 16 + k_group * 4)));
                    asm volatile(
                        "{\n\t"
                        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                        "}"
                        :: "r"(sfb_full_addr + (stage_3) * 8) : "memory");
                    stage_3 += 1;
                    if (stage_3 == 3) { stage_3 = 0; _phase_sfb_free ^= 1; }
                }
                unsigned int nm_3 = m_tile_3 + step_m;
                unsigned int nn_3 = n_tile_3 + step_n;
                if (nm_3 >= (unsigned int)grid_m) {
                    nm_3 = nm_3 - (unsigned int)grid_m;
                    nn_3 = nn_3 + 1;
                }
                m_tile_3 = nm_3;
                n_tile_3 = nn_3;
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            #pragma unroll 1
            for (int __3 = 0; __3 < 3; __3++) {
                mbarrier_wait(sfb_free_addr + (stage_3) * 8, _phase_sfb_free);
                stage_3 += 1;
                if (stage_3 == 3) { stage_3 = 0; _phase_sfb_free ^= 1; }
            }
        }
    }
    // ---- Role: copy_sfa ----
    if (warp == 13) {
        { // copy_sfa_main
            unsigned int trips_4 = 0;
            if (first_tile < live_tiles) {
                trips_4 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage_4 = 0;
            unsigned int _phase_sfa_full = 0;
            unsigned int _phase_k_done_2 = 1;
            #pragma unroll 1
            for (unsigned int _i_2 = 0; _i_2 < trips_4; _i_2++) {
                #pragma unroll 1
                for (int _iter_k = 0; _iter_k < K_tiles; _iter_k++) {
                    mbarrier_wait(sfa_full_addr + (stage_4) * 8, _phase_sfa_full);
                    mbarrier_wait(k_done_addr + (stage_4) * 8, _phase_k_done_2);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    uint32_t _elected_0 = elect_sync();
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_1 = ((((uint64_t)(smem_sfa_addr + stage_4 * 2048)) & 0x3FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_sfa + stage_4 * 16)), "l"(_tcgen05_cp_desc_1), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_2 = ((((uint64_t)(smem_sfa_addr + stage_4 * 2048 + 512)) & 0x3FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_sfa + (stage_4 * 16 + 4))), "l"(_tcgen05_cp_desc_2), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_3 = ((((uint64_t)(smem_sfa_addr + stage_4 * 2048 + 1024)) & 0x3FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_sfa + (stage_4 * 16 + 8))), "l"(_tcgen05_cp_desc_3), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_4 = ((((uint64_t)(smem_sfa_addr + stage_4 * 2048 + 1536)) & 0x3FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_sfa + (stage_4 * 16 + 12))), "l"(_tcgen05_cp_desc_4), "r"(_elected_0)
                            : "memory");
                    }
                    elect_commit2(tmem_sfa_full_addr + (stage_4) * 8, sfa_free_addr + (stage_4) * 8);
                    stage_4 += 1;
                    if (stage_4 == 3) { stage_4 = 0; _phase_sfa_full ^= 1; _phase_k_done_2 ^= 1; }
                }
            }
            #pragma unroll 1
            for (int __4 = 0; __4 < 3; __4++) {
                mbarrier_wait(k_done_addr + (stage_4) * 8, _phase_k_done_2);
                stage_4 += 1;
                if (stage_4 == 3) { stage_4 = 0; _phase_sfa_full ^= 1; _phase_k_done_2 ^= 1; }
            }
        }
    }
    // ---- Role: copy_sfb ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // copy_sfb_main
            unsigned int trips_5 = 0;
            if (first_tile < live_tiles) {
                trips_5 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage_5 = 0;
            const int lane_0_1 = lane;
            const int tmem_lane_base = warp % 4 * 32;
            alignas(8) unsigned int word[4];
            unsigned int _phase_sfb_full = 0;
            unsigned int _phase_k_done_3 = 1;
            #pragma unroll 1
            for (unsigned int _i_3 = 0; _i_3 < trips_5; _i_3++) {
                #pragma unroll 1
                for (int _iter_k_1 = 0; _iter_k_1 < K_tiles; _iter_k_1++) {
                    mbarrier_wait(sfb_full_addr + (stage_5) * 8, _phase_sfb_full);
                    mbarrier_wait(k_done_addr + (stage_5) * 8, _phase_k_done_3);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    word[0] = 0;
                    if (lane_0_1 < 8) {
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word[0])) : "r"(smem_sfb_addr + stage_5 * 128 + (unsigned int)(lane_0_1 / 8 * 128 + lane_0_1 % 8 * 4)));
                    }
                    word[1] = 0;
                    if (lane_0_1 < 8) {
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word[1])) : "r"(smem_sfb_addr + stage_5 * 128 + (unsigned int)(lane_0_1 / 8 * 128 + 32 + lane_0_1 % 8 * 4)));
                    }
                    word[2] = 0;
                    if (lane_0_1 < 8) {
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word[2])) : "r"(smem_sfb_addr + stage_5 * 128 + (unsigned int)(lane_0_1 / 8 * 128 + 64 + lane_0_1 % 8 * 4)));
                    }
                    word[3] = 0;
                    if (lane_0_1 < 8) {
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word[3])) : "r"(smem_sfb_addr + stage_5 * 128 + (unsigned int)(lane_0_1 / 8 * 128 + 96 + lane_0_1 % 8 * 4)));
                    }
                    mbarrier_arrive(sfb_free_addr + (stage_5) * 8);
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(tmem_sfb + (unsigned int)(tmem_lane_base << 16) + stage_5 * 8 + 0), "r"(word[0]));
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(tmem_sfb + (unsigned int)(tmem_lane_base << 16) + stage_5 * 8 + 2), "r"((word + 1)[0]));
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(tmem_sfb + (unsigned int)(tmem_lane_base << 16) + stage_5 * 8 + 4), "r"((word + 2)[0]));
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(tmem_sfb + (unsigned int)(tmem_lane_base << 16) + stage_5 * 8 + 6), "r"((word + 3)[0]));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(tmem_sfb_full_addr + (stage_5) * 8);
                    stage_5 += 1;
                    if (stage_5 == 3) { stage_5 = 0; _phase_sfb_full ^= 1; _phase_k_done_3 ^= 1; }
                }
            }
            #pragma unroll 1
            for (int __5 = 0; __5 < 3; __5++) {
                mbarrier_wait(k_done_addr + (stage_5) * 8, _phase_k_done_3);
                stage_5 += 1;
                if (stage_5 == 3) { stage_5 = 0; _phase_sfb_full ^= 1; _phase_k_done_3 ^= 1; }
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 14) {
        { // mma_main
            unsigned int trips_6 = 0;
            if (first_tile < live_tiles) {
                trips_6 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            unsigned int stage_6 = 0;
            unsigned int acc_stage = 0;
            unsigned int _phase_mma_free = 1;
            unsigned int _phase_a_full = 0;
            #pragma unroll 1
            for (unsigned int _i_4 = 0; _i_4 < trips_6; _i_4++) {
                mbarrier_wait(mma_free_addr + (acc_stage) * 8, _phase_mma_free);
                #pragma unroll 2
                for (int iter_k_4 = 0; iter_k_4 < K_tiles; iter_k_4++) {
                    mbarrier_wait(a_full_addr + (stage_6) * 8, _phase_a_full);
                    mbarrier_wait(b_full_addr + (stage_6) * 8, _phase_a_full);
                    mbarrier_wait(tmem_sfa_full_addr + (stage_6) * 8, _phase_a_full);
                    mbarrier_wait(tmem_sfb_full_addr + (stage_6) * 8, _phase_a_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int _mma_a_lo_0 = make_warp_uniform((((smem_a_addr) >> 4) & 0x3FFF) + (stage_6) * 4096);
                    int _mma_b_lo_0 = make_warp_uniform((((smem_b_addr) >> 4) & 0x3FFF) + (stage_6) * 256);
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_0) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_0) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 0, b_desc + 0,
                            0x8820000U, tmem_sfa + stage_6 * 16, tmem_sfb + stage_6 * 8, ((((iter_k_4 == 0) ? 1 : 0)) ? 0 : 1));
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 2, b_desc + 2,
                            0x28820010U, tmem_sfa + stage_6 * 16, tmem_sfb + stage_6 * 8, 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 4, b_desc + 4,
                            0x48820020U, tmem_sfa + stage_6 * 16, tmem_sfb + stage_6 * 8, 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 6, b_desc + 6,
                            0x68820030U, tmem_sfa + stage_6 * 16, tmem_sfb + stage_6 * 8, 1);
                    }
                    int _mma_a_lo_1 = make_warp_uniform((((smem_a_addr + 16384) >> 4) & 0x3FFF) + (stage_6) * 4096);
                    int _mma_b_lo_1 = make_warp_uniform((((smem_b_addr + 1024) >> 4) & 0x3FFF) + (stage_6) * 256);
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_1) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_1) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 0, b_desc + 0,
                            0x8820000U, tmem_sfa + (stage_6 * 16 + 4), tmem_sfb + (stage_6 * 8 + 2), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 2, b_desc + 2,
                            0x28820010U, tmem_sfa + (stage_6 * 16 + 4), tmem_sfb + (stage_6 * 8 + 2), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 4, b_desc + 4,
                            0x48820020U, tmem_sfa + (stage_6 * 16 + 4), tmem_sfb + (stage_6 * 8 + 2), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 6, b_desc + 6,
                            0x68820030U, tmem_sfa + (stage_6 * 16 + 4), tmem_sfb + (stage_6 * 8 + 2), 1);
                    }
                    int _mma_a_lo_2 = make_warp_uniform((((smem_a_addr + 32768) >> 4) & 0x3FFF) + (stage_6) * 4096);
                    int _mma_b_lo_2 = make_warp_uniform((((smem_b_addr + 2048) >> 4) & 0x3FFF) + (stage_6) * 256);
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_2) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_2) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 0, b_desc + 0,
                            0x8820000U, tmem_sfa + (stage_6 * 16 + 8), tmem_sfb + (stage_6 * 8 + 4), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 2, b_desc + 2,
                            0x28820010U, tmem_sfa + (stage_6 * 16 + 8), tmem_sfb + (stage_6 * 8 + 4), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 4, b_desc + 4,
                            0x48820020U, tmem_sfa + (stage_6 * 16 + 8), tmem_sfb + (stage_6 * 8 + 4), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 6, b_desc + 6,
                            0x68820030U, tmem_sfa + (stage_6 * 16 + 8), tmem_sfb + (stage_6 * 8 + 4), 1);
                    }
                    int _mma_a_lo_3 = make_warp_uniform((((smem_a_addr + 49152) >> 4) & 0x3FFF) + (stage_6) * 4096);
                    int _mma_b_lo_3 = make_warp_uniform((((smem_b_addr + 3072) >> 4) & 0x3FFF) + (stage_6) * 256);
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_3) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_3) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 0, b_desc + 0,
                            0x8820000U, tmem_sfa + (stage_6 * 16 + 12), tmem_sfb + (stage_6 * 8 + 6), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 2, b_desc + 2,
                            0x28820010U, tmem_sfa + (stage_6 * 16 + 12), tmem_sfb + (stage_6 * 8 + 6), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 4, b_desc + 4,
                            0x48820020U, tmem_sfa + (stage_6 * 16 + 12), tmem_sfb + (stage_6 * 8 + 6), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 8)), a_desc + 6, b_desc + 6,
                            0x68820030U, tmem_sfa + (stage_6 * 16 + 12), tmem_sfb + (stage_6 * 8 + 6), 1);
                    }
                    if (iter_k_4 + 1 == K_tiles) {
                        elect_commit2(k_done_addr + (stage_6) * 8, mma_full_addr + (acc_stage) * 8);
                    } else {
                        elect_commit(k_done_addr + (stage_6) * 8);
                    }
                    stage_6 += 1;
                    if (stage_6 == 3) { stage_6 = 0; _phase_a_full ^= 1; }
                }
                acc_stage += 1;
                if (acc_stage == 2) { acc_stage = 0; _phase_mma_free ^= 1; }
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
        { // epilogue_main
            unsigned int trips_7 = 0;
            if (first_tile < live_tiles) {
                trips_7 = (live_tiles - first_tile + tile_step - 1) / tile_step;
            }
            const int warp_0 = warp;
            const int lane_1 = lane;
            const int tmem_lane_base_1 = warp % 4 * 32;
            unsigned int acc_stage_1 = 0;
            int base_row = warp_0 * 16 + lane_1 / 4 * 2;
            int sf_block = warp_0 / 2;
            int sfc_row_group_stride = (M_out + 127) / 128 * 32;
            alignas(8) float values[4] = {0};
            alignas(8) float block_max[2] = {0};
            unsigned int m_tile_4 = first_m;
            unsigned int n_tile_4 = first_n;
            unsigned int _phase_mma_full = 0;
            #pragma unroll 1
            for (unsigned int _i_5 = 0; _i_5 < trips_7; _i_5++) {
                alignas(8) int vec_9[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_expert + (n_tile_4))) : "memory");
                    vec_9[0] = (int32_t)_scalar_bits_0;
                }
                int expert_2 = vec_9[0];
                alignas(8) int vec_10[1];
                {
                    uint32_t _scalar_bits_1;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_1) : "l"((const void*)(tile_mn_limit + (n_tile_4))) : "memory");
                    vec_10[0] = (int32_t)_scalar_bits_1;
                }
                int valid_rows_1 = (int)vec_10[0] - (int)n_tile_4 * 8;
                float cl = clamp_limit[expert_2];
                float al = act_alpha[expert_2];
                float be = act_beta[expert_2];
                float neg_cl;
                asm("neg.ftz.f32 %0, %1;" : "=f"(neg_cl) : "f"(cl));
                float neg_al_log2e;
                asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(neg_al_log2e) : "f"(al), "f"(-1.442695f));
                mbarrier_wait(mma_full_addr + (acc_stage_1) * 8, _phase_mma_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                int acc_offset = acc_stage_1 * 8;
                alignas(8) float _tmem_load_0[4];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                    " {%0, %1, %2, %3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[3]))
                    : "r"(taddr + (unsigned int)(tmem_lane_base_1 << 16) + (unsigned int)acc_offset));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                alignas(8) float _tmem_load_1[4];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x1.b32"
                    " {%0, %1, %2, %3}, [%4];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[3]))
                    : "r"(taddr + (unsigned int)(tmem_lane_base_1 + 16 << 16) + (unsigned int)acc_offset));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("cp.async.bulk.wait_group.read 0;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("barrier.sync 7, 128;" ::: "memory");
                for (int token_group = 0; token_group < 1; token_group++) {
                    float x0 = 0.0f;
                    float x1 = 0.0f;
                    float x0_c = 0.0f;
                    float x1_c = 0.0f;
                    float sig = 0.0f;
                    float swish = 0.0f;
                    float value = 0.0f;
                    x0 = _tmem_load_0[token_group * 4];
                    x1 = _tmem_load_0[token_group * 4 + 2];
                    float _max_3;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_3) : "f"(x0), "f"(neg_cl));
                    float _min_2;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_2) : "f"(_max_3), "f"(cl));
                    x0_c = _min_2;
                    float _max_5;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_5) : "f"(x1), "f"(-3.4028235e+38f));
                    float _min_4;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_4) : "f"(_max_5), "f"(cl));
                    x1_c = _min_4;
                    float _exp2_8 = approx_exp2(mul_f32_rn_ftz(x1_c, neg_al_log2e));
                    float _add_7;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_7) : "f"(1.0f), "f"(_exp2_8));
                    float _rcp_6 = approx_rcp(_add_7);
                    sig = _rcp_6;
                    swish = mul_f32_rn_ftz(x1_c, sig);
                    float _add_9;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_9) : "f"(x0_c), "f"(be));
                    value = mul_f32_rn_ftz(_add_9, swish);
                    values[token_group * 4] = value;
                    x0 = _tmem_load_0[token_group * 4 + 1];
                    x1 = _tmem_load_0[token_group * 4 + 2 + 1];
                    float _max_11;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_11) : "f"(x0), "f"(neg_cl));
                    float _min_10;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_10) : "f"(_max_11), "f"(cl));
                    x0_c = _min_10;
                    float _max_13;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_13) : "f"(x1), "f"(-3.4028235e+38f));
                    float _min_12;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_12) : "f"(_max_13), "f"(cl));
                    x1_c = _min_12;
                    float _exp2_16 = approx_exp2(mul_f32_rn_ftz(x1_c, neg_al_log2e));
                    float _add_15;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_15) : "f"(1.0f), "f"(_exp2_16));
                    float _rcp_14 = approx_rcp(_add_15);
                    sig = _rcp_14;
                    swish = mul_f32_rn_ftz(x1_c, sig);
                    float _add_17;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_17) : "f"(x0_c), "f"(be));
                    value = mul_f32_rn_ftz(_add_17, swish);
                    values[token_group * 4 + 1] = value;
                    x0 = _tmem_load_1[token_group * 4];
                    x1 = _tmem_load_1[token_group * 4 + 2];
                    float _max_19;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_19) : "f"(x0), "f"(neg_cl));
                    float _min_18;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_18) : "f"(_max_19), "f"(cl));
                    x0_c = _min_18;
                    float _max_21;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_21) : "f"(x1), "f"(-3.4028235e+38f));
                    float _min_20;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_20) : "f"(_max_21), "f"(cl));
                    x1_c = _min_20;
                    float _exp2_24 = approx_exp2(mul_f32_rn_ftz(x1_c, neg_al_log2e));
                    float _add_23;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_23) : "f"(1.0f), "f"(_exp2_24));
                    float _rcp_22 = approx_rcp(_add_23);
                    sig = _rcp_22;
                    swish = mul_f32_rn_ftz(x1_c, sig);
                    float _add_25;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_25) : "f"(x0_c), "f"(be));
                    value = mul_f32_rn_ftz(_add_25, swish);
                    values[token_group * 4 + 2] = value;
                    x0 = _tmem_load_1[token_group * 4 + 1];
                    x1 = _tmem_load_1[token_group * 4 + 2 + 1];
                    float _max_27;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_27) : "f"(x0), "f"(neg_cl));
                    float _min_26;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_26) : "f"(_max_27), "f"(cl));
                    x0_c = _min_26;
                    float _max_29;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_29) : "f"(x1), "f"(-3.4028235e+38f));
                    float _min_28;
                    asm("min.ftz.f32 %0, %1, %2;" : "=f"(_min_28) : "f"(_max_29), "f"(cl));
                    x1_c = _min_28;
                    float _exp2_32 = approx_exp2(mul_f32_rn_ftz(x1_c, neg_al_log2e));
                    float _add_31;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_31) : "f"(1.0f), "f"(_exp2_32));
                    float _rcp_30 = approx_rcp(_add_31);
                    sig = _rcp_30;
                    swish = mul_f32_rn_ftz(x1_c, sig);
                    float _add_33;
                    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(_add_33) : "f"(x0_c), "f"(be));
                    value = mul_f32_rn_ftz(_add_33, swish);
                    values[token_group * 4 + 2 + 1] = value;
                    float bm0;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(bm0) : "f"(fabsf(values[token_group * 4])), "f"(fabsf(values[token_group * 4 + 2])));
                    float bm1;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(bm1) : "f"(fabsf(values[token_group * 4 + 1])), "f"(fabsf(values[token_group * 4 + 3])));
                    float _shfl_xor_sync_35 = __shfl_xor_sync(0xFFFFFFFF, bm0, 4);
                    float _max_34;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_34) : "f"(bm0), "f"(_shfl_xor_sync_35));
                    bm0 = _max_34;
                    float _shfl_xor_sync_37 = __shfl_xor_sync(0xFFFFFFFF, bm1, 4);
                    float _max_36;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_36) : "f"(bm1), "f"(_shfl_xor_sync_37));
                    bm1 = _max_36;
                    float _shfl_xor_sync_39 = __shfl_xor_sync(0xFFFFFFFF, bm0, 8);
                    float _max_38;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_38) : "f"(bm0), "f"(_shfl_xor_sync_39));
                    bm0 = _max_38;
                    float _shfl_xor_sync_41 = __shfl_xor_sync(0xFFFFFFFF, bm1, 8);
                    float _max_40;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_40) : "f"(bm1), "f"(_shfl_xor_sync_41));
                    bm1 = _max_40;
                    float _shfl_xor_sync_43 = __shfl_xor_sync(0xFFFFFFFF, bm0, 16);
                    float _max_42;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_42) : "f"(bm0), "f"(_shfl_xor_sync_43));
                    bm0 = _max_42;
                    float _shfl_xor_sync_45 = __shfl_xor_sync(0xFFFFFFFF, bm1, 16);
                    float _max_44;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(_max_44) : "f"(bm1), "f"(_shfl_xor_sync_45));
                    bm1 = _max_44;
                    block_max[token_group * 2] = bm0;
                    block_max[token_group * 2 + 1] = bm1;
                    int token0 = lane_1 % 4 * 2 + token_group * 8;
                    if (lane_1 < 4) {
                        amax_smem[warp_0 * 8 + token0] = bm0;
                        amax_smem[warp_0 * 8 + token0 + 1] = bm1;
                    }
                }
                asm volatile("barrier.sync 7, 128;" ::: "memory");
                for (int token_group_1 = 0; token_group_1 < 1; token_group_1++) {
                    int token0_1 = lane_1 % 4 * 2 + token_group_1 * 8;
                    int token1 = token0_1 + 1;
                    float peer0 = amax_smem[(warp_0 ^ 1) * 8 + token0_1];
                    float peer1 = amax_smem[(warp_0 ^ 1) * 8 + token1];
                    float amax0;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(amax0) : "f"(block_max[token_group_1 * 2]), "f"(peer0));
                    float amax1;
                    asm("max.ftz.f32 %0, %1, %2;" : "=f"(amax1) : "f"(block_max[token_group_1 * 2 + 1]), "f"(peer1));
                    uint32_t _setp_46_bits;
                    asm("{ .reg .pred p; setp.ge.ftz.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(_setp_46_bits) : "f"(amax0), "f"(1.1754944e-38f));
                    bool _setp_46 = _setp_46_bits != 0;
                    amax0 = ((_setp_46) ? amax0 : 0.0f);
                    uint32_t _setp_47_bits;
                    asm("{ .reg .pred p; setp.ge.ftz.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(_setp_47_bits) : "f"(amax1), "f"(1.1754944e-38f));
                    bool _setp_47 = _setp_47_bits != 0;
                    amax1 = ((_setp_47) ? amax1 : 0.0f);
                    uint32_t _setp_48_bits;
                    asm("{ .reg .pred p; setp.neu.ftz.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(_setp_48_bits) : "f"(amax0), "f"(0.0f));
                    bool _setp_48 = _setp_48_bits != 0;
                    float sf0_src = ((_setp_48) ? amax0 : 448.0f);
                    float sf0;
                    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(sf0) : "f"(sf0_src), "f"(0.002232143f));
                    uint32_t _setp_49_bits;
                    asm("{ .reg .pred p; setp.neu.ftz.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(_setp_49_bits) : "f"(amax1), "f"(0.0f));
                    bool _setp_49 = _setp_49_bits != 0;
                    float sf1_src = ((_setp_49) ? amax1 : 448.0f);
                    float sf1;
                    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(sf1) : "f"(sf1_src), "f"(0.002232143f));
                    uint16_t _ue8m0x2_f32_0;
                    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(_ue8m0x2_f32_0) : "f"(sf1), "f"(sf0));
                    unsigned int code0 = (unsigned int)_ue8m0x2_f32_0 & 255;
                    unsigned int code1 = (unsigned int)_ue8m0x2_f32_0 >> 8 & 255;
                    float inv0 = __uint_as_float(254 - code0 << 23);
                    float inv1 = __uint_as_float(254 - code1 << 23);
                    float2 _f32x2_mul_a_50 = make_float2(values[token_group_1 * 4], values[token_group_1 * 4 + 2]);
                    float2 _f32x2_mul_b_51 = make_float2(inv0, inv0);
                    float2 scaled0;
                    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&scaled0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_50), "l"(*(const unsigned long long*)&_f32x2_mul_b_51));
                    float2 _f32x2_mul_a_52 = make_float2(values[token_group_1 * 4 + 1], values[token_group_1 * 4 + 3]);
                    float2 _f32x2_mul_b_53 = make_float2(inv1, inv1);
                    float2 scaled1;
                    asm("mul.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&scaled1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_52), "l"(*(const unsigned long long*)&_f32x2_mul_b_53));
                    uint16_t _e4m3x2_f32_0;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_0) : "f"(scaled0.y), "f"(scaled0.x));
                    uint16_t _e4m3x2_f32_1;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(_e4m3x2_f32_1) : "f"(scaled1.y), "f"(scaled1.x));
                    if (warp_0 % 2 == 0 && lane_1 < 8) {
                        int token_sel = token0_1 + lane_1 / 4;
                        unsigned int code_sel = ((lane_1 / 4 == 0) ? code0 : code1);
                        int elt_n = n_tile_4 * 8 + (unsigned int)token_sel;
                        int elt_m_block = m_tile_4 * 2 + (unsigned int)sf_block;
                        int sf_index = elt_n / 8 * sfc_row_group_stride + elt_m_block / 4 * 32 + elt_n % 8 * 4 + elt_m_block % 4;
                        if (token_sel < valid_rows_1) {
                            *(reinterpret_cast<unsigned char*>(SFC + sf_index) + (0)) = (unsigned char)(code_sel);
                        }
                    }
                    int flat0 = token0_1 * 64 + base_row;
                    int flat1 = token1 * 64 + base_row;
                    epi_pairs[flat0 / 2 ^ flat0 / 128 % 4 * 8] = _e4m3x2_f32_0;
                    epi_pairs[flat1 / 2 ^ flat1 / 128 % 4 * 8] = _e4m3x2_f32_1;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 7, 128;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        int padding_rows = (8 - valid_rows_1 % 8) % 8;
                        tma_store_4d((&C), m_tile_4 * 64, padding_rows, 1073741824, n_tile_4 * 8 - (unsigned int)padding_rows + 1073741824, epi_staging_addr);
                    }
                }
                asm volatile("cp.async.bulk.commit_group;");
                asm volatile("barrier.sync 7, 128;" ::: "memory");
                if (elect_sync()) {
                    mbarrier_arrive(mma_free_addr + (acc_stage_1) * 8);
                }
                acc_stage_1 += 1;
                if (acc_stage_1 == 2) { acc_stage_1 = 0; _phase_mma_full ^= 1; }
                unsigned int nm_4 = m_tile_4 + step_m;
                unsigned int nn_4 = n_tile_4 + step_n;
                if (nm_4 >= (unsigned int)grid_m) {
                    nm_4 = nm_4 - (unsigned int)grid_m;
                    nn_4 = nn_4 + 1;
                }
                m_tile_4 = nm_4;
                n_tile_4 = nn_4;
            }
            asm volatile("cp.async.bulk.wait_group.read 0;");
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(128));
    }
}

} // extern "C"
