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






__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_4d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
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

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_cake_fused_moe_mxfp8_a6bd03bf1be94d035424(const __grid_constant__ CUtensorMap A, const __grid_constant__ CUtensorMap B, const __grid_constant__ CUtensorMap SFA, const __grid_constant__ CUtensorMap SFB, const __grid_constant__ CUtensorMap C, int* __restrict__ tile_expert, int* __restrict__ tile_mn_limit, int* __restrict__ num_tiles, int* __restrict__ work_counter, int grid_m, int max_tiles, int K_tiles)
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
    #define work_full_addr (mbar_base + 248)
    #define work_empty_addr (mbar_base + 272)
    #define throttle_full_addr (mbar_base + 296)
    #define throttle_empty_addr (mbar_base + 320)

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
    uint8_t* smem_b = reinterpret_cast<uint8_t*>(smem_raw + 99328);
    const int smem_b_addr = smem + 99328;
    __nv_bfloat16* epi_staging = reinterpret_cast<__nv_bfloat16*>(smem_raw + 123904);
    const int epi_staging_addr = smem + 123904;
    unsigned long long* epi_staging_u64 = reinterpret_cast<unsigned long long*>(smem_raw + 123904);
    const int epi_staging_u64_addr = smem + 123904;
    uint8_t* smem_sfa = reinterpret_cast<uint8_t*>(smem_raw + 132096);
    const int smem_sfa_addr = smem + 132096;
    uint8_t* smem_sfb = reinterpret_cast<uint8_t*>(smem_raw + 135168);
    const int smem_sfb_addr = smem + 135168;
    unsigned int* work_response = reinterpret_cast<unsigned int*>(smem_raw + 135936);
    const int work_response_addr = smem + 135936;

    // Kernel setup ops
    alignas(8) int vec_load[1];
    {
        uint32_t _scalar_bits_0;
        asm volatile("ld.global.b32 %0, [%1];"
            : "=r"(_scalar_bits_0) : "l"((const void*)(num_tiles + (0))) : "memory");
        vec_load[0] = (int32_t)_scalar_bits_0;
    }
    unsigned int num_live = (unsigned int)vec_load[0];
    unsigned int first = (unsigned int)bid;
    unsigned int first_m = first % (unsigned int)grid_m;
    unsigned int first_n = first / (unsigned int)grid_m;

    // Mbarrier init (43 barriers at smem_raw[0..344))

    if (warp == 0) {
        // --- pipeline 'k_pipe' ---
        // a_full: 3 barriers, init_count=1
        // b_full: 3 barriers, init_count=1
        // sfa_full: 3 barriers, init_count=1
        // sfb_full: 3 barriers, init_count=1
        // sfa_free: 3 barriers, init_count=1
        // sfb_free: 3 barriers, init_count=1
        // tmem_sfa_full: 3 barriers, init_count=1
        // tmem_sfb_full: 3 barriers, init_count=128
        // k_done: 3 barriers, init_count=1
        // --- pipeline 'mma_pipe' ---
        // mma_full: 2 barriers, init_count=1
        // mma_free: 2 barriers, init_count=128
        // --- pipeline 'work_pipe' ---
        // work_full: 3 barriers, init_count=1
        // work_empty: 3 barriers, init_count=480
        // --- pipeline 'throttle_pipe' ---
        // throttle_full: 3 barriers, init_count=32
        // throttle_empty: 3 barriers, init_count=32
        // Warp-cooperative initialization in physical record order.
        uint32_t _mbarrier_init_count_0_0 = 1;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(31), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(29), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(24), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(21), "r"((uint32_t)(1)));
        mbarrier_init(smem + 0 + lane * 8, _mbarrier_init_count_0_0);
        uint32_t _mbarrier_init_count_0_32 = 32;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(5), "r"((uint32_t)(480)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(2), "r"((uint32_t)(1)));
        if (lane < 11) {
            mbarrier_init(smem + 256 + lane * 8, _mbarrier_init_count_0_32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }

    __syncthreads();

    // TMEM alloc (128 columns, 100 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 344);
    if (warp == 0) {
        int _tmem_hold = smem + 344;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(128) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_accum = taddr;
    const unsigned int tmem_sfa = taddr + 64;
    const unsigned int tmem_sfb = taddr + 88;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");
    }

    // ---- Role: load_a ----
    if (warp == 10) {
        { // load_a_main
            unsigned int live_tiles = num_live * (unsigned int)grid_m;
            unsigned int stage = 0;
            unsigned int work_stage = 0;
            unsigned int throttle_stage = 0;
            unsigned int valid = (unsigned int)(first < live_tiles);
            unsigned int m_tile = first_m;
            unsigned int n_tile = first_n;
            unsigned int _phase_throttle_empty = 1;
            unsigned int _phase_k_done = 1;
            unsigned int _phase_work_full = 0;
            #pragma unroll 1
            for (unsigned int _tile = 0; _tile < (unsigned int)grid_m * (unsigned int)max_tiles; _tile++) {
                if (valid == 0) {
                    break;
                }
                alignas(8) int vec_load_0[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_expert + (n_tile))) : "memory");
                    vec_load_0[0] = (int32_t)_scalar_bits_0;
                }
                int expert = vec_load_0[0];
                unsigned int min_1 = ((n_tile + 1) < ((unsigned int)max_tiles - 1) ? (n_tile + 1) : ((unsigned int)max_tiles - 1));
                alignas(8) int vec_load_2[1];
                {
                    uint32_t _scalar_bits_1;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_1) : "l"((const void*)(tile_expert + (min_1))) : "memory");
                    vec_load_2[0] = (int32_t)_scalar_bits_1;
                }
                int next_expert = vec_load_2[0];
                unsigned int max_1 = ((n_tile) > (1) ? (n_tile) : (1));
                alignas(8) int vec_load_3[1];
                {
                    uint32_t _scalar_bits_2;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_2) : "l"((const void*)(tile_expert + (max_1 - 1))) : "memory");
                    vec_load_3[0] = (int32_t)_scalar_bits_2;
                }
                int prev_expert = vec_load_3[0];
                unsigned long long policy = 1364590687093260288ull;
                if (num_live > n_tile + 1) {
                    if (next_expert == expert) {
                        policy = 1152921504606846976ull;
                    }
                }
                if (n_tile > 0) {
                    if (prev_expert == expert) {
                        policy = 1152921504606846976ull;
                    }
                }
                mbarrier_wait(throttle_empty_addr + (throttle_stage) * 8, _phase_throttle_empty);
                mbarrier_arrive(throttle_full_addr + (throttle_stage) * 8);
                throttle_stage += 1;
                if (throttle_stage == 3) { throttle_stage = 0; _phase_throttle_empty ^= 1; }
                #pragma unroll 1
                for (int iter_k = 0; iter_k < K_tiles; iter_k++) {
                    mbarrier_wait(k_done_addr + (stage) * 8, _phase_k_done);
                    if (elect_sync()) {
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_a_addr + stage * 32768), "l"((&A)), "r"(0), "r"(m_tile * 128), "r"(iter_k * 2), "r"(expert),
                               "r"(a_full_addr + (stage) * 8), "l"(policy) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_a_addr + stage * 32768 + 16384), "l"((&A)), "r"(0), "r"(m_tile * 128), "r"(iter_k * 2 + 1), "r"(expert),
                               "r"(a_full_addr + (stage) * 8), "l"(policy) : "memory");
                        mbarrier_arrive_expect_tx(a_full_addr + (stage) * 8, 32768);
                    }
                    stage += 1;
                    if (stage == 3) { stage = 0; _phase_k_done ^= 1; }
                }
                mbarrier_wait(work_full_addr + (work_stage) * 8, _phase_work_full);
                int index = work_stage * 4;
                unsigned int valid_0 = work_response[index];
                unsigned int m_tile_1 = work_response[index + 1];
                unsigned int n_tile_2 = work_response[index + 2];
                mbarrier_arrive(work_empty_addr + (work_stage) * 8);
                work_stage += 1;
                if (work_stage == 3) { work_stage = 0; _phase_work_full ^= 1; }
                valid = valid_0;
                m_tile = m_tile_1;
                n_tile = n_tile_2;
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
    if (warp == 8) {
        { // load_b_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int live_tiles_1 = num_live * (unsigned int)grid_m;
            unsigned int stage_1 = 0;
            unsigned int work_stage_1 = 0;
            unsigned int valid_1 = (unsigned int)(first < live_tiles_1);
            unsigned int m_tile_2 = 0;
            unsigned int n_tile_1 = first_n;
            unsigned int _phase_k_done_1 = 1;
            unsigned int _phase_work_full_1 = 0;
            #pragma unroll 1
            for (unsigned int _tile_1 = 0; _tile_1 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_1++) {
                if (valid_1 == 0) {
                    break;
                }
                alignas(8) int vec_load_4[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_mn_limit + (n_tile_1))) : "memory");
                    vec_load_4[0] = (int32_t)_scalar_bits_0;
                }
                int valid_rows = vec_load_4[0] - (int)n_tile_1 * 32;
                int padding_rows = (32 - valid_rows % 32) % 32;
                #pragma unroll 1
                for (int iter_k_1 = 0; iter_k_1 < K_tiles; iter_k_1++) {
                    mbarrier_wait(k_done_addr + (stage_1) * 8, _phase_k_done_1);
                    if (elect_sync()) {
                        tma_4d_gmem2smem(smem_b_addr + stage_1 * 8192, (&B), iter_k_1 * 256, padding_rows, 1073741824, n_tile_1 * 32 - (unsigned int)padding_rows + 1073741824, b_full_addr + (stage_1) * 8);
                        tma_4d_gmem2smem(smem_b_addr + stage_1 * 8192 + 4096, (&B), iter_k_1 * 256 + 128, padding_rows, 1073741824, n_tile_1 * 32 - (unsigned int)padding_rows + 1073741824, b_full_addr + (stage_1) * 8);
                        mbarrier_arrive_expect_tx(b_full_addr + (stage_1) * 8, 8192);
                    }
                    stage_1 += 1;
                    if (stage_1 == 3) { stage_1 = 0; _phase_k_done_1 ^= 1; }
                }
                mbarrier_wait(work_full_addr + (work_stage_1) * 8, _phase_work_full_1);
                int index_1 = work_stage_1 * 4;
                unsigned int valid_0_1 = work_response[index_1];
                unsigned int m_tile_1_1 = work_response[index_1 + 1];
                unsigned int n_tile_2_1 = work_response[index_1 + 2];
                mbarrier_arrive(work_empty_addr + (work_stage_1) * 8);
                work_stage_1 += 1;
                if (work_stage_1 == 3) { work_stage_1 = 0; _phase_work_full_1 ^= 1; }
                valid_1 = valid_0_1;
                m_tile_2 = m_tile_1_1;
                n_tile_1 = n_tile_2_1;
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
    if (warp == 11) {
        { // load_sfa_main
            unsigned int live_tiles_2 = num_live * (unsigned int)grid_m;
            unsigned int stage_2 = 0;
            unsigned int work_stage_2 = 0;
            unsigned int valid_2 = (unsigned int)(first < live_tiles_2);
            unsigned int m_tile_3 = first_m;
            unsigned int n_tile_3 = first_n;
            unsigned int _phase_sfa_free = 1;
            unsigned int _phase_work_full_2 = 0;
            #pragma unroll 1
            for (unsigned int _tile_2 = 0; _tile_2 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_2++) {
                if (valid_2 == 0) {
                    break;
                }
                alignas(8) int vec_load_5[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_expert + (n_tile_3))) : "memory");
                    vec_load_5[0] = (int32_t)_scalar_bits_0;
                }
                int expert_sfa = vec_load_5[0];
                unsigned int min_1_1 = ((n_tile_3 + 1) < ((unsigned int)max_tiles - 1) ? (n_tile_3 + 1) : ((unsigned int)max_tiles - 1));
                alignas(8) int vec_load_6[1];
                {
                    uint32_t _scalar_bits_1;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_1) : "l"((const void*)(tile_expert + (min_1_1))) : "memory");
                    vec_load_6[0] = (int32_t)_scalar_bits_1;
                }
                int next_expert_1 = vec_load_6[0];
                unsigned int max_1_1 = ((n_tile_3) > (1) ? (n_tile_3) : (1));
                alignas(8) int vec_load_7[1];
                {
                    uint32_t _scalar_bits_2;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_2) : "l"((const void*)(tile_expert + (max_1_1 - 1))) : "memory");
                    vec_load_7[0] = (int32_t)_scalar_bits_2;
                }
                int prev_expert_1 = vec_load_7[0];
                unsigned long long policy_1 = 1364590687093260288ull;
                if (num_live > n_tile_3 + 1) {
                    if (next_expert_1 == expert_sfa) {
                        policy_1 = 1152921504606846976ull;
                    }
                }
                if (n_tile_3 > 0) {
                    if (prev_expert_1 == expert_sfa) {
                        policy_1 = 1152921504606846976ull;
                    }
                }
                unsigned int sf_tile = (unsigned int)expert_sfa * (unsigned int)grid_m + m_tile_3;
                #pragma unroll 1
                for (int iter_k_2 = 0; iter_k_2 < K_tiles; iter_k_2++) {
                    mbarrier_wait(sfa_free_addr + (stage_2) * 8, _phase_sfa_free);
                    if (elect_sync()) {
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_sfa_addr + stage_2 * 1024), "l"((&SFA)), "r"(0), "r"(0), "r"(iter_k_2 * 2), "r"(sf_tile),
                               "r"(sfa_full_addr + (stage_2) * 8), "l"(policy_1) : "memory");
                        mbarrier_arrive_expect_tx(sfa_full_addr + (stage_2) * 8, 1024);
                    }
                    stage_2 += 1;
                    if (stage_2 == 3) { stage_2 = 0; _phase_sfa_free ^= 1; }
                }
                mbarrier_wait(work_full_addr + (work_stage_2) * 8, _phase_work_full_2);
                int index_2 = work_stage_2 * 4;
                unsigned int valid_0_2 = work_response[index_2];
                unsigned int m_tile_1_2 = work_response[index_2 + 1];
                unsigned int n_tile_2_2 = work_response[index_2 + 2];
                mbarrier_arrive(work_empty_addr + (work_stage_2) * 8);
                work_stage_2 += 1;
                if (work_stage_2 == 3) { work_stage_2 = 0; _phase_work_full_2 ^= 1; }
                valid_2 = valid_0_2;
                m_tile_3 = m_tile_1_2;
                n_tile_3 = n_tile_2_2;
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
    if (warp == 9) {
        { // load_sfb_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int live_tiles_3 = num_live * (unsigned int)grid_m;
            unsigned int stage_3 = 0;
            unsigned int work_stage_3 = 0;
            unsigned int valid_3 = (unsigned int)(first < live_tiles_3);
            unsigned int m_tile_4 = 0;
            unsigned int n_tile_4 = first_n;
            unsigned int _phase_sfb_free = 1;
            unsigned int _phase_work_full_3 = 0;
            #pragma unroll 1
            for (unsigned int _tile_3 = 0; _tile_3 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_3++) {
                if (valid_3 == 0) {
                    break;
                }
                #pragma unroll 1
                for (int iter_k_3 = 0; iter_k_3 < K_tiles; iter_k_3++) {
                    mbarrier_wait(sfb_free_addr + (stage_3) * 8, _phase_sfb_free);
                    if (elect_sync()) {
                        tma_3d_gmem2smem(smem_sfb_addr + stage_3 * 256, (&SFB), 0, iter_k_3 * 2, n_tile_4 * 4, sfb_full_addr + (stage_3) * 8);
                        mbarrier_arrive_expect_tx(sfb_full_addr + (stage_3) * 8, 256);
                    }
                    stage_3 += 1;
                    if (stage_3 == 3) { stage_3 = 0; _phase_sfb_free ^= 1; }
                }
                mbarrier_wait(work_full_addr + (work_stage_3) * 8, _phase_work_full_3);
                int index_3 = work_stage_3 * 4;
                unsigned int valid_0_3 = work_response[index_3];
                unsigned int m_tile_1_3 = work_response[index_3 + 1];
                unsigned int n_tile_2_3 = work_response[index_3 + 2];
                mbarrier_arrive(work_empty_addr + (work_stage_3) * 8);
                work_stage_3 += 1;
                if (work_stage_3 == 3) { work_stage_3 = 0; _phase_work_full_3 ^= 1; }
                valid_3 = valid_0_3;
                m_tile_4 = m_tile_1_3;
                n_tile_4 = n_tile_2_3;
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
    if (warp == 12) {
        { // copy_sfa_main
            unsigned int live_tiles_4 = num_live * (unsigned int)grid_m;
            unsigned int stage_4 = 0;
            unsigned int work_stage_4 = 0;
            unsigned int valid_4 = (unsigned int)(first < live_tiles_4);
            unsigned int m_tile_5 = 0;
            unsigned int n_tile_5 = 0;
            unsigned int _phase_sfa_full = 0;
            unsigned int _phase_k_done_2 = 1;
            unsigned int _phase_work_full_4 = 0;
            #pragma unroll 1
            for (unsigned int _tile_4 = 0; _tile_4 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_4++) {
                if (valid_4 == 0) {
                    break;
                }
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
                        uint64_t _tcgen05_cp_desc_1 = ((((uint64_t)(smem_sfa_addr + stage_4 * 1024)) & 0x3FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_sfa + stage_4 * 8)), "l"(_tcgen05_cp_desc_1), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_2 = ((((uint64_t)(smem_sfa_addr + stage_4 * 1024 + 512)) & 0x3FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_sfa + (stage_4 * 8 + 4))), "l"(_tcgen05_cp_desc_2), "r"(_elected_0)
                            : "memory");
                    }
                    elect_commit2(tmem_sfa_full_addr + (stage_4) * 8, sfa_free_addr + (stage_4) * 8);
                    stage_4 += 1;
                    if (stage_4 == 3) { stage_4 = 0; _phase_sfa_full ^= 1; _phase_k_done_2 ^= 1; }
                }
                mbarrier_wait(work_full_addr + (work_stage_4) * 8, _phase_work_full_4);
                int index_4 = work_stage_4 * 4;
                unsigned int valid_0_4 = work_response[index_4];
                unsigned int m_tile_1_4 = work_response[index_4 + 1];
                unsigned int n_tile_2_4 = work_response[index_4 + 2];
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(work_empty_addr + (work_stage_4) * 8);
                work_stage_4 += 1;
                if (work_stage_4 == 3) { work_stage_4 = 0; _phase_work_full_4 ^= 1; }
                valid_4 = valid_0_4;
                m_tile_5 = m_tile_1_4;
                n_tile_5 = n_tile_2_4;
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
            unsigned int live_tiles_5 = num_live * (unsigned int)grid_m;
            unsigned int stage_5 = 0;
            unsigned int work_stage_5 = 0;
            unsigned int valid_5 = (unsigned int)(first < live_tiles_5);
            unsigned int m_tile_6 = 0;
            unsigned int n_tile_6 = 0;
            const int lane_0 = lane;
            const int tmem_lane_base = warp % 4 * 32;
            alignas(8) unsigned int word[1];
            unsigned int _phase_sfb_full = 0;
            unsigned int _phase_k_done_3 = 1;
            unsigned int _phase_work_full_5 = 0;
            #pragma unroll 1
            for (unsigned int _tile_5 = 0; _tile_5 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_5++) {
                if (valid_5 == 0) {
                    break;
                }
                #pragma unroll 1
                for (int _iter_k_1 = 0; _iter_k_1 < K_tiles; _iter_k_1++) {
                    mbarrier_wait(sfb_full_addr + (stage_5) * 8, _phase_sfb_full);
                    mbarrier_wait(k_done_addr + (stage_5) * 8, _phase_k_done_3);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    word[0] = 0;
                    if (lane_0 < 32) {
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word[0])) : "r"(smem_sfb_addr + stage_5 * 256 + (unsigned int)(lane_0 / 8 * 64 + lane_0 % 8 * 4)));
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(tmem_sfb + (unsigned int)(tmem_lane_base << 16) + stage_5 * 4 + 0), "r"(word[0]));
                    word[0] = 0;
                    if (lane_0 < 32) {
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word[0])) : "r"(smem_sfb_addr + stage_5 * 256 + (unsigned int)(lane_0 / 8 * 64 + 32 + lane_0 % 8 * 4)));
                    }
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x1.b32"
                        " [%0], {%1};"
                        :: "r"(tmem_sfb + (unsigned int)(tmem_lane_base << 16) + stage_5 * 4 + 2), "r"(word[0]));
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(tmem_sfb_full_addr + (stage_5) * 8);
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    if (warp == 4) {
                        if (elect_sync()) {
                            mbarrier_arrive(sfb_free_addr + (stage_5) * 8);
                        }
                    }
                    stage_5 += 1;
                    if (stage_5 == 3) { stage_5 = 0; _phase_sfb_full ^= 1; _phase_k_done_3 ^= 1; }
                }
                mbarrier_wait(work_full_addr + (work_stage_5) * 8, _phase_work_full_5);
                int index_5 = work_stage_5 * 4;
                unsigned int valid_0_5 = work_response[index_5];
                unsigned int m_tile_1_5 = work_response[index_5 + 1];
                unsigned int n_tile_2_5 = work_response[index_5 + 2];
                mbarrier_arrive(work_empty_addr + (work_stage_5) * 8);
                work_stage_5 += 1;
                if (work_stage_5 == 3) { work_stage_5 = 0; _phase_work_full_5 ^= 1; }
                valid_5 = valid_0_5;
                m_tile_6 = m_tile_1_5;
                n_tile_6 = n_tile_2_5;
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
    if (warp == 13) {
        { // mma_main
            unsigned int live_tiles_6 = num_live * (unsigned int)grid_m;
            unsigned int stage_6 = 0;
            unsigned int acc_stage = 0;
            unsigned int work_stage_6 = 0;
            unsigned int valid_6 = (unsigned int)(first < live_tiles_6);
            unsigned int m_tile_7 = 0;
            unsigned int n_tile_7 = 0;
            unsigned int _phase_mma_free = 1;
            unsigned int _phase_a_full = 0;
            unsigned int _phase_work_full_6 = 0;
            #pragma unroll 1
            for (unsigned int _tile_6 = 0; _tile_6 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_6++) {
                if (valid_6 == 0) {
                    break;
                }
                mbarrier_wait(mma_free_addr + (acc_stage) * 8, _phase_mma_free);
                #pragma unroll 2
                for (int iter_k_4 = 0; iter_k_4 < K_tiles; iter_k_4++) {
                    mbarrier_wait(a_full_addr + (stage_6) * 8, _phase_a_full);
                    mbarrier_wait(b_full_addr + (stage_6) * 8, _phase_a_full);
                    mbarrier_wait(tmem_sfa_full_addr + (stage_6) * 8, _phase_a_full);
                    mbarrier_wait(tmem_sfb_full_addr + (stage_6) * 8, _phase_a_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int _mma_a_lo_0 = make_warp_uniform((((smem_a_addr) >> 4) & 0x3FFF) + (stage_6) * 2048);
                    int _mma_b_lo_0 = make_warp_uniform((((smem_b_addr) >> 4) & 0x3FFF) + (stage_6) * 512);
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_0) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_0) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 0, b_desc + 0,
                            0x8880000U, tmem_sfa + stage_6 * 8, tmem_sfb + stage_6 * 4, ((((iter_k_4 == 0) ? 1 : 0)) ? 0 : 1));
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 2, b_desc + 2,
                            0x28880010U, tmem_sfa + stage_6 * 8, tmem_sfb + stage_6 * 4, 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 4, b_desc + 4,
                            0x48880020U, tmem_sfa + stage_6 * 8, tmem_sfb + stage_6 * 4, 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 6, b_desc + 6,
                            0x68880030U, tmem_sfa + stage_6 * 8, tmem_sfb + stage_6 * 4, 1);
                    }
                    int _mma_a_lo_1 = make_warp_uniform((((smem_a_addr + 16384) >> 4) & 0x3FFF) + (stage_6) * 2048);
                    int _mma_b_lo_1 = make_warp_uniform((((smem_b_addr + 4096) >> 4) & 0x3FFF) + (stage_6) * 512);
                    {
                        uint64_t a_desc = ((uint64_t)(uint32_t)_mma_a_lo_1) | ((uint64_t)0x40004040 << 32);
                        uint64_t b_desc = ((uint64_t)(uint32_t)_mma_b_lo_1) | ((uint64_t)0x40004040 << 32);

                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 0, b_desc + 0,
                            0x8880000U, tmem_sfa + (stage_6 * 8 + 4), tmem_sfb + (stage_6 * 4 + 2), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 2, b_desc + 2,
                            0x28880010U, tmem_sfa + (stage_6 * 8 + 4), tmem_sfb + (stage_6 * 4 + 2), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 4, b_desc + 4,
                            0x48880020U, tmem_sfa + (stage_6 * 8 + 4), tmem_sfb + (stage_6 * 4 + 2), 1);
                        tcgen05_mma_mxf8_bs_elect((tmem_accum + (acc_stage * 32)), a_desc + 6, b_desc + 6,
                            0x68880030U, tmem_sfa + (stage_6 * 8 + 4), tmem_sfb + (stage_6 * 4 + 2), 1);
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
                mbarrier_wait(work_full_addr + (work_stage_6) * 8, _phase_work_full_6);
                int index_6 = work_stage_6 * 4;
                unsigned int valid_0_6 = work_response[index_6];
                unsigned int m_tile_1_6 = work_response[index_6 + 1];
                unsigned int n_tile_2_6 = work_response[index_6 + 2];
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(work_empty_addr + (work_stage_6) * 8);
                work_stage_6 += 1;
                if (work_stage_6 == 3) { work_stage_6 = 0; _phase_work_full_6 ^= 1; }
                valid_6 = valid_0_6;
                m_tile_7 = m_tile_1_6;
                n_tile_7 = n_tile_2_6;
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 160;");
        { // epilogue_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int live_tiles_7 = num_live * (unsigned int)grid_m;
            const int warp_0 = warp;
            const int lane_1 = lane;
            unsigned int acc_stage_1 = 0;
            unsigned int work_stage_7 = 0;
            unsigned int valid_7 = (unsigned int)(first < live_tiles_7);
            unsigned int m_tile_8 = first_m;
            unsigned int n_tile_8 = first_n;
            int base_feature = warp_0 * 32 + lane_1 / 4 * 4;
            int base_token = lane_1 % 4 * 2;
            alignas(8) float converted[4];
            alignas(8) unsigned int packed[2];
            unsigned int _phase_mma_full = 0;
            unsigned int _phase_work_full_7 = 0;
            #pragma unroll 1
            for (unsigned int _tile_7 = 0; _tile_7 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_7++) {
                if (valid_7 == 0) {
                    break;
                }
                alignas(8) int vec_load_8[1];
                {
                    uint32_t _scalar_bits_0;
                    asm volatile("ld.global.b32 %0, [%1];"
                        : "=r"(_scalar_bits_0) : "l"((const void*)(tile_mn_limit + (n_tile_8))) : "memory");
                    vec_load_8[0] = (int32_t)_scalar_bits_0;
                }
                int valid_rows_1 = vec_load_8[0] - (int)n_tile_8 * 32;
                mbarrier_wait(mma_full_addr + (acc_stage_1) * 8, _phase_mma_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                unsigned int acc_offset = acc_stage_1 * 32;
                alignas(8) float _tmem_load_0[16];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_0[15]))
                    : "r"(taddr + (unsigned int)(warp_0 * 32 << 16) + acc_offset));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                alignas(8) float _tmem_load_1[16];
                asm volatile(
                    "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                    : "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&_tmem_load_1[15]))
                    : "r"(taddr + (unsigned int)(warp_0 * 32 + 16 << 16) + acc_offset));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("cp.async.bulk.wait_group.read 0;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                for (int token_group = 0; token_group < 4; token_group++) {
                    int token_1_0 = base_token + token_group * 8;
                    converted[0] = _tmem_load_0[token_group * 4];
                    converted[1] = _tmem_load_0[token_group * 4 + 2];
                    converted[2] = _tmem_load_1[token_group * 4];
                    converted[3] = _tmem_load_1[token_group * 4 + 2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(converted[_lp*2 + 0], converted[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    int swizzle_feature_2_0 = token_1_0 % 8 * 8;
                    if (base_feature < 64) {
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(epi_staging_u64_addr + (unsigned int)((token_1_0 * 64 + (base_feature ^ swizzle_feature_2_0)) * 2)), "r"(packed[0]), "r"(packed[1]) : "memory");
                    } else {
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(epi_staging_u64_addr + (unsigned int)((2048 + token_1_0 * 64 + (base_feature - 64 ^ swizzle_feature_2_0)) * 2)), "r"(packed[0]), "r"(packed[1]) : "memory");
                    }
                    int token_1_1 = base_token + token_group * 8 + 1;
                    converted[0] = _tmem_load_0[token_group * 4 + 1];
                    converted[1] = _tmem_load_0[token_group * 4 + 1 + 2];
                    converted[2] = _tmem_load_1[token_group * 4 + 1];
                    converted[3] = _tmem_load_1[token_group * 4 + 1 + 2];
                    #pragma unroll
                    for (int _lp = 0; _lp < 2; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(converted[_lp*2 + 0], converted[_lp*2+1 + 0]));
                        packed[_lp] = *(uint32_t*)&_bf2;
                    }
                    int swizzle_feature_2_1 = token_1_1 % 8 * 8;
                    if (base_feature < 64) {
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(epi_staging_u64_addr + (unsigned int)((token_1_1 * 64 + (base_feature ^ swizzle_feature_2_1)) * 2)), "r"(packed[0]), "r"(packed[1]) : "memory");
                    } else {
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(epi_staging_u64_addr + (unsigned int)((2048 + token_1_1 * 64 + (base_feature - 64 ^ swizzle_feature_2_1)) * 2)), "r"(packed[0]), "r"(packed[1]) : "memory");
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                if (warp == 0) {
                    if (elect_sync()) {
                        int padding_rows_1 = (32 - valid_rows_1 % 32) % 32;
                        tma_store_4d((&C), m_tile_8 * 128, padding_rows_1, 1073741824, n_tile_8 * 32 - (unsigned int)padding_rows_1 + 1073741824, epi_staging_addr);
                        tma_store_4d((&C), m_tile_8 * 128 + 64, padding_rows_1, 1073741824, n_tile_8 * 32 - (unsigned int)padding_rows_1 + 1073741824, epi_staging_addr + 4096);
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                }
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(mma_free_addr + (acc_stage_1) * 8);
                acc_stage_1 += 1;
                if (acc_stage_1 == 2) { acc_stage_1 = 0; _phase_mma_full ^= 1; }
                mbarrier_wait(work_full_addr + (work_stage_7) * 8, _phase_work_full_7);
                int index_7 = work_stage_7 * 4;
                unsigned int valid_0_7 = work_response[index_7];
                unsigned int m_tile_1_7 = work_response[index_7 + 1];
                unsigned int n_tile_2_7 = work_response[index_7 + 2];
                mbarrier_arrive(work_empty_addr + (work_stage_7) * 8);
                work_stage_7 += 1;
                if (work_stage_7 == 3) { work_stage_7 = 0; _phase_work_full_7 ^= 1; }
                valid_7 = valid_0_7;
                m_tile_8 = m_tile_1_7;
                n_tile_8 = n_tile_2_7;
            }
            asm volatile("cp.async.bulk.wait_group.read 0;");
        }
    }
    // ---- Role: work_id ----
    if (warp == 14) {
        { // work_id_main
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int live_tiles_8 = num_live * (unsigned int)grid_m;
            unsigned int work_stage_8 = 0;
            unsigned int throttle_stage_1 = 0;
            unsigned int valid_8 = (unsigned int)(first < live_tiles_8);
            unsigned int m_tile_9 = 0;
            unsigned int n_tile_9 = 0;
            unsigned int static_next = first;
            unsigned int _phase_throttle_full = 0;
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_work_full_8 = 0;
            #pragma unroll 1
            for (unsigned int _tile_8 = 0; _tile_8 < (unsigned int)grid_m * (unsigned int)max_tiles; _tile_8++) {
                if (valid_8 == 0) {
                    break;
                }
                mbarrier_wait(throttle_full_addr + (throttle_stage_1) * 8, _phase_throttle_full);
                mbarrier_arrive(throttle_empty_addr + (throttle_stage_1) * 8);
                throttle_stage_1 += 1;
                if (throttle_stage_1 == 3) { throttle_stage_1 = 0; _phase_throttle_full ^= 1; }
                mbarrier_wait(work_empty_addr + (work_stage_8) * 8, _phase_work_empty);
                static_next = static_next + (unsigned int)num_bids;
                if (elect_sync()) {
                    unsigned int claim = static_next;
                    if (static_next >= (unsigned int)num_bids * 3) {
                        int _atomic_fetch_add_0 = atomicAdd(work_counter, 1);
                        claim = (unsigned int)_atomic_fetch_add_0 + (unsigned int)num_bids * 3;
                    }
                    int index_8 = work_stage_8 * 4;
                    work_response[index_8] = (unsigned int)(claim < live_tiles_8);
                    work_response[index_8 + 1] = claim % (unsigned int)grid_m;
                    work_response[index_8 + 2] = claim / (unsigned int)grid_m;
                    work_response[index_8 + 3] = 0;
                    mbarrier_arrive(work_full_addr + (work_stage_8) * 8);
                }
                __syncwarp();
                mbarrier_wait(work_full_addr + (work_stage_8) * 8, _phase_work_full_8);
                int index_9 = work_stage_8 * 4;
                unsigned int valid_0_8 = work_response[index_9];
                unsigned int m_tile_1_8 = work_response[index_9 + 1];
                unsigned int n_tile_2_8 = work_response[index_9 + 2];
                mbarrier_arrive(work_empty_addr + (work_stage_8) * 8);
                work_stage_8 += 1;
                if (work_stage_8 == 3) { work_stage_8 = 0; _phase_work_empty ^= 1; _phase_work_full_8 ^= 1; }
                valid_8 = valid_0_8;
                m_tile_9 = m_tile_1_8;
                n_tile_9 = n_tile_2_8;
            }
            if (elect_sync()) {
                __threadfence();
                int retired = atomicAdd(work_counter + 1, 1);
                if (retired == num_bids - 1) {
                    __threadfence();
                    work_counter[0] = 0;
                    work_counter[1] = 0;
                }
            }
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
