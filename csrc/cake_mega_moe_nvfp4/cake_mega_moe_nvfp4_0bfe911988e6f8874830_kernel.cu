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
template <typename T, int Capacity = 8>
struct __align__(16) CakePeerPointerTable { T* ptrs[Capacity]; };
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


__device__ __forceinline__ uint32_t mbarrier_try_wait(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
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




__device__ __forceinline__ void tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2(
    int taddr, uint64_t a_desc, uint64_t b_desc, uint32_t i_desc,
    int sfa_taddr, int sfb_taddr, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16"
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




__device__ __forceinline__ void tmem_st_x16_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8,"
        "  %9, %10, %11, %12, %13, %14, %15, %16};"
        :: "r"(tmem_addr),
           "f"(src[0]),  "f"(src[1]),  "f"(src[2]),  "f"(src[3]),
           "f"(src[4]),  "f"(src[5]),  "f"(src[6]),  "f"(src[7]),
           "f"(src[8]),  "f"(src[9]),  "f"(src[10]), "f"(src[11]),
           "f"(src[12]), "f"(src[13]), "f"(src[14]), "f"(src[15]));
}


__device__ __forceinline__ void tmem_st_x32_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8,"
        "  %9, %10, %11, %12, %13, %14, %15, %16,"
        "  %17, %18, %19, %20, %21, %22, %23, %24,"
        "  %25, %26, %27, %28, %29, %30, %31, %32};"
        :: "r"(tmem_addr),
           "f"(src[0]),  "f"(src[1]),  "f"(src[2]),  "f"(src[3]),
           "f"(src[4]),  "f"(src[5]),  "f"(src[6]),  "f"(src[7]),
           "f"(src[8]),  "f"(src[9]),  "f"(src[10]), "f"(src[11]),
           "f"(src[12]), "f"(src[13]), "f"(src[14]), "f"(src[15]),
           "f"(src[16]), "f"(src[17]), "f"(src[18]), "f"(src[19]),
           "f"(src[20]), "f"(src[21]), "f"(src[22]), "f"(src[23]),
           "f"(src[24]), "f"(src[25]), "f"(src[26]), "f"(src[27]),
           "f"(src[28]), "f"(src[29]), "f"(src[30]), "f"(src[31]));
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


__device__ __forceinline__ float2 add_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)




__device__ __forceinline__ void tma_3d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4}], [%5];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z),
           "r"(mbar_addr) : "memory");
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


__device__ __forceinline__ void tma_store_2d(
    const void *tmap, int x, int y, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2}], [%3];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(smem_addr) : "memory");
}


__device__ __forceinline__ void cp_async_bulk_gmem2smem(
    unsigned smem_addr, const void* gmem_ptr, unsigned bytes, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes), "r"(mbar_addr)
        : "memory");
}





__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}


__device__ __forceinline__ unsigned int __as_u32(float v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
    return u;
}
__device__ __forceinline__ unsigned int __as_u32(__nv_bfloat162 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}
__device__ __forceinline__ unsigned int __as_u32(unsigned int v) { return v; }
__device__ __forceinline__ unsigned int __as_u32(int v) {
    unsigned int u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(v));
    return u;
}

__device__ __forceinline__ float mul_f32_rn_noftz(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

template <typename T> __device__ __forceinline__ T cake_floor_mod(T a, T b) {
    const T r = a % b;
    return (r != 0) & ((r ^ b) < 0) ? r + b : r;
}

extern "C" {

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_mega_moe_nvfp4_0bfe911988e6f8874830(const __grid_constant__ CUtensorMap W1, const __grid_constant__ CUtensorMap S1, const __grid_constant__ CUtensorMap W2, const __grid_constant__ CUtensorMap S2, const __grid_constant__ CUtensorMap pool_b, const __grid_constant__ CUtensorMap pool_sfb, const __grid_constant__ CUtensorMap fc1_out_st, const __grid_constant__ CUtensorMap fc1_out_ld, const __grid_constant__ CUtensorMap fc1_out_sfb, const __grid_constant__ CUtensorMap pool_b16, const __grid_constant__ CUtensorMap fc1_out_ld16, const __grid_constant__ CUtensorMap pool_sfb1, const __grid_constant__ CUtensorMap fc1_out_sfb1, uint8_t* __restrict__ pool_data, uint8_t* __restrict__ pool_sf, uint8_t* __restrict__ fc1_out_sf, int* __restrict__ pool_expert_base, int* __restrict__ expert_counts, float* __restrict__ fc1_alpha, float* __restrict__ fc2_alpha, float* __restrict__ norm_const, unsigned int* __restrict__ fc1_ready, unsigned int* __restrict__ fc1_done, unsigned int* __restrict__ sync_words, int* __restrict__ sorted_metadata_ready, int* __restrict__ push_table_ready, int* __restrict__ router_size_counter, int* __restrict__ router_histogram_done, int* __restrict__ source_base_ready, int num_ctas, int e_pad, int block_words, int size_counter_words, int push_ctas, int mega_pg_world, int mega_pg_rank, const __grid_constant__ CakePeerPointerTable<unsigned int> mega_pg_flags, uint8_t* activation, const __grid_constant__ CakePeerPointerTable<uint8_t> activation_peers, uint8_t* activation_sf, const __grid_constant__ CakePeerPointerTable<uint8_t> activation_sf_peers, int* sizes, const __grid_constant__ CakePeerPointerTable<int> sizes_peers, int* sizes_ready, const __grid_constant__ CakePeerPointerTable<int> sizes_ready_peers, int* metadata_ready, const __grid_constant__ CakePeerPointerTable<int> metadata_ready_peers, long long* token_src_metadata, const __grid_constant__ CakePeerPointerTable<long long> token_src_metadata_peers, int* x_ready, const __grid_constant__ CakePeerPointerTable<int> x_ready_peers, int* tail_ready, const __grid_constant__ CakePeerPointerTable<int> tail_ready_peers, float* fc1_topk_scores, const __grid_constant__ CakePeerPointerTable<float> fc1_topk_scores_peers, __nv_bfloat16* pre_reduced, const __grid_constant__ CakePeerPointerTable<__nv_bfloat16> pre_reduced_peers)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(pool_expert_base));
    __builtin_assume(__isGlobal(pool_expert_base));
    asm volatile("" : "+l"(expert_counts));
    __builtin_assume(__isGlobal(expert_counts));

    const int tid = threadIdx.x;
    const int warp = make_warp_uniform(tid / 32);
    const int lane = tid % 32;

    extern __shared__ __align__(1024) char smem_raw[];
    int smem;
    asm volatile("{ .reg .u64 smem_ptr; cvta.to.shared.u64 smem_ptr, %1; cvt.u32.u64 %0, smem_ptr; }" : "=r"(smem) : "l"(smem_raw));
    smem = make_warp_uniform(smem);

    const int mbar_base = smem;
    #define af_addr (mbar_base + 0)
    #define ae_addr (mbar_base + 48)
    #define cf_addr (mbar_base + 96)
    #define ce_addr (mbar_base + 112)
    #define lo_addr (mbar_base + 128)
    #define tf_addr (mbar_base + 144)
    #define pull_0_addr (mbar_base + 152)
    #define pull_1_addr (mbar_base + 168)
    #define pull_2_addr (mbar_base + 184)
    #define pull_3_addr (mbar_base + 200)
    #define sfull_addr (mbar_base + 216)
    #define sempty_addr (mbar_base + 248)
    #define work_full_addr (mbar_base + 280)
    #define work_empty_addr (mbar_base + 312)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    uint8_t* sm_epi = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sm_epi_addr = smem + 1024;
    uint8_t* sm_f2 = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int sm_f2_addr = smem + 1024;
    uint8_t* sm_fc1 = reinterpret_cast<uint8_t*>(smem_raw + 19456);
    const int sm_fc1_addr = smem + 19456;
    uint8_t* sm_pull = reinterpret_cast<uint8_t*>(smem_raw + 27648);
    const int sm_pull_addr = smem + 27648;
    unsigned int* work_cells = reinterpret_cast<unsigned int*>(smem_raw + 59904);
    const int work_cells_addr = smem + 59904;
    uint8_t* sm_a = reinterpret_cast<uint8_t*>(smem_raw + 60416);
    const int sm_a_addr = smem + 60416;
    uint8_t* sm_b = reinterpret_cast<uint8_t*>(smem_raw + 158720);
    const int sm_b_addr = smem + 158720;
    uint8_t* sm_sfa = reinterpret_cast<uint8_t*>(smem_raw + 257024);
    const int sm_sfa_addr = smem + 257024;
    uint8_t* sm_sfb = reinterpret_cast<uint8_t*>(smem_raw + 269312);
    const int sm_sfb_addr = smem + 269312;
    uint8_t* sm_bt = reinterpret_cast<uint8_t*>(smem_raw + 293888);
    const int sm_bt_addr = smem + 293888;
    uint8_t* sm_sfbt = reinterpret_cast<uint8_t*>(smem_raw + 318464);
    const int sm_sfbt_addr = smem + 318464;

    // Mbarrier init (43 barriers at smem_raw[0..344))

    if (warp == 0) {
        // --- pipeline 'ap' ---
        // af: 6 barriers, init_count=4
        // ae: 6 barriers, init_count=1
        // --- pipeline 'cp' ---
        // cf: 2 barriers, init_count=1
        // ce: 2 barriers, init_count=256
        // --- pipeline 'lp' ---
        // lo: 2 barriers, init_count=256
        // --- pipeline 'tp' ---
        // tf: 1 barriers, init_count=256
        // pull_0: 2 barriers, init_count=1
        // pull_1: 2 barriers, init_count=1
        // pull_2: 2 barriers, init_count=1
        // pull_3: 2 barriers, init_count=1
        // --- pipeline 'sp' ---
        // sfull: 4 barriers, init_count=128
        // sempty: 4 barriers, init_count=1
        // --- pipeline 'wq' ---
        // work_full: 4 barriers, init_count=1
        // work_empty: 4 barriers, init_count=480
        // Warp-cooperative initialization in physical record order.
        uint32_t _mbarrier_init_count_0_0 = 1;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(31), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(27), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(19), "r"((uint32_t)(256)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(14), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(6), "r"((uint32_t)(4)));
        mbarrier_init(smem + 0 + lane * 8, _mbarrier_init_count_0_0);
        uint32_t _mbarrier_init_count_0_32 = 480;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(7), "r"((uint32_t)(1)));
        if (lane < 11) {
            mbarrier_init(smem + 256 + lane * 8, _mbarrier_init_count_0_32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (576 columns, 576 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 344);
    if (warp == 0) {
        int _tmem_hold = smem + 344;
        asm volatile("tcgen05.alloc.exclusive.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(576) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int accum = taddr;
    const unsigned int tm_sfa = taddr + 512;
    const unsigned int tm_sfb = taddr + 528;
    const unsigned int allocation_padding = taddr + 560;

    // ---- Role: epi ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 256;");
        { // epi_main
            unsigned int cst = 0;
            unsigned int sst = 0;
            unsigned int lcur = 0;
            int cta = cta_rank;
            unsigned long long peer_base[8];
            peer_base[0] = 0ull;
            if (0 < mega_pg_world) {
                peer_base[0] = (unsigned long long)pre_reduced_peers.ptrs[0];
            }
            peer_base[1] = 0ull;
            if (1 < mega_pg_world) {
                peer_base[1] = (unsigned long long)pre_reduced_peers.ptrs[1];
            }
            peer_base[2] = 0ull;
            if (2 < mega_pg_world) {
                peer_base[2] = (unsigned long long)pre_reduced_peers.ptrs[2];
            }
            peer_base[3] = 0ull;
            if (3 < mega_pg_world) {
                peer_base[3] = (unsigned long long)pre_reduced_peers.ptrs[3];
            }
            peer_base[4] = 0ull;
            if (4 < mega_pg_world) {
                peer_base[4] = (unsigned long long)pre_reduced_peers.ptrs[4];
            }
            peer_base[5] = 0ull;
            if (5 < mega_pg_world) {
                peer_base[5] = (unsigned long long)pre_reduced_peers.ptrs[5];
            }
            peer_base[6] = 0ull;
            if (6 < mega_pg_world) {
                peer_base[6] = (unsigned long long)pre_reduced_peers.ptrs[6];
            }
            peer_base[7] = 0ull;
            if (7 < mega_pg_world) {
                peer_base[7] = (unsigned long long)pre_reduced_peers.ptrs[7];
            }
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            int epi_copy = metadata_ready[0] & 1;
            unsigned int wst = 0;
            alignas(8) int no_pend[1];
            alignas(8) int fpend[1];
            fpend[0] = -1;
            int nit = 0;
            int part = 0;
            int _min_2 = ((expert_counts[0]) < (1) ? (expert_counts[0]) : (1));
            int _max_1 = ((expert_counts[0] + 191 >> 8) > (_min_2) ? (expert_counts[0] + 191 >> 8) : (_min_2));
            part = part + _max_1;
            int _min_4 = ((expert_counts[1]) < (1) ? (expert_counts[1]) : (1));
            int _max_3 = ((expert_counts[1] + 191 >> 8) > (_min_4) ? (expert_counts[1] + 191 >> 8) : (_min_4));
            part = part + _max_3;
            int _min_6 = ((expert_counts[2]) < (1) ? (expert_counts[2]) : (1));
            int _max_5 = ((expert_counts[2] + 191 >> 8) > (_min_6) ? (expert_counts[2] + 191 >> 8) : (_min_6));
            part = part + _max_5;
            int _min_8 = ((expert_counts[3]) < (1) ? (expert_counts[3]) : (1));
            int _max_7 = ((expert_counts[3] + 191 >> 8) > (_min_8) ? (expert_counts[3] + 191 >> 8) : (_min_8));
            part = part + _max_7;
            int _min_10 = ((expert_counts[4]) < (1) ? (expert_counts[4]) : (1));
            int _max_9 = ((expert_counts[4] + 191 >> 8) > (_min_10) ? (expert_counts[4] + 191 >> 8) : (_min_10));
            part = part + _max_9;
            int _min_12 = ((expert_counts[5]) < (1) ? (expert_counts[5]) : (1));
            int _max_11 = ((expert_counts[5] + 191 >> 8) > (_min_12) ? (expert_counts[5] + 191 >> 8) : (_min_12));
            part = part + _max_11;
            int _min_14 = ((expert_counts[6]) < (1) ? (expert_counts[6]) : (1));
            int _max_13 = ((expert_counts[6] + 191 >> 8) > (_min_14) ? (expert_counts[6] + 191 >> 8) : (_min_14));
            part = part + _max_13;
            int _min_16 = ((expert_counts[7]) < (1) ? (expert_counts[7]) : (1));
            int _max_15 = ((expert_counts[7] + 191 >> 8) > (_min_16) ? (expert_counts[7] + 191 >> 8) : (_min_16));
            part = part + _max_15;
            int _min_18 = ((expert_counts[8]) < (1) ? (expert_counts[8]) : (1));
            int _max_17 = ((expert_counts[8] + 191 >> 8) > (_min_18) ? (expert_counts[8] + 191 >> 8) : (_min_18));
            part = part + _max_17;
            int _min_20 = ((expert_counts[9]) < (1) ? (expert_counts[9]) : (1));
            int _max_19 = ((expert_counts[9] + 191 >> 8) > (_min_20) ? (expert_counts[9] + 191 >> 8) : (_min_20));
            part = part + _max_19;
            int _min_22 = ((expert_counts[10]) < (1) ? (expert_counts[10]) : (1));
            int _max_21 = ((expert_counts[10] + 191 >> 8) > (_min_22) ? (expert_counts[10] + 191 >> 8) : (_min_22));
            part = part + _max_21;
            int _min_24 = ((expert_counts[11]) < (1) ? (expert_counts[11]) : (1));
            int _max_23 = ((expert_counts[11] + 191 >> 8) > (_min_24) ? (expert_counts[11] + 191 >> 8) : (_min_24));
            part = part + _max_23;
            int total = part * 52;
            int lag_s = 5;
            int ticket = 0;
            int s = 0;
            int sb = 0;
            int count1 = expert_counts[0];
            int count2 = 0;
            int _min_26 = ((count1) < (1) ? (count1) : (1));
            int _max_25 = ((count1 + 191 >> 8) > (_min_26) ? (count1 + 191 >> 8) : (_min_26));
            int n1 = _max_25 * 24;
            int n2 = 0;
            int d1_3 = 0;
            int f1 = 0;
            int b1 = 0;
            int d2_3 = 0;
            int f2 = 0;
            int b2 = 0;
            unsigned int _phase_work_full = 0;
            unsigned int _phase_cf = 0;
            unsigned int _phase_sempty = 1;
            #pragma unroll 1
            for (int it = 0; it < total + 1; it++) {
                mbarrier_wait(work_full_addr + (wst) * 8, _phase_work_full);
                ticket = (int)work_cells[wst * 4];
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wst) * 8), "r"(1), "r"((uint32_t)(1 + (ticket >> 31))) : "memory");
                wst += 1;
                if (wst == 4) { wst = 0; _phase_work_full ^= 1; }
                if (ticket >= total) {
                    break;
                }
                while (ticket >= sb + n1 + n2) {
                    sb = sb + n1 + n2;
                    d1_3 = d1_3 + (count1 + 63 & -64);
                    f1 = f1 + (count1 + 127 & -128);
                    int _min_28 = ((count1) < (1) ? (count1) : (1));
                    int _max_27 = ((count1 + 191 >> 8) > (_min_28) ? (count1 + 191 >> 8) : (_min_28));
                    b1 = b1 + _max_27;
                    d2_3 = d2_3 + (count2 + 63 & -64);
                    f2 = f2 + (count2 + 127 & -128);
                    int _min_30 = ((count2) < (1) ? (count2) : (1));
                    int _max_29 = ((count2 + 191 >> 8) > (_min_30) ? (count2 + 191 >> 8) : (_min_30));
                    b2 = b2 + _max_29;
                    s = s + 1;
                    count1 = 0;
                    if (s < 12) {
                        count1 = expert_counts[s];
                    }
                    count2 = 0;
                    if (s >= lag_s) {
                        count2 = expert_counts[s - lag_s];
                    }
                    int _min_32 = ((count1) < (1) ? (count1) : (1));
                    int _max_31 = ((count1 + 191 >> 8) > (_min_32) ? (count1 + 191 >> 8) : (_min_32));
                    n1 = _max_31 * 24;
                    int _min_34 = ((count2) < (1) ? (count2) : (1));
                    int _max_33 = ((count2 + 191 >> 8) > (_min_34) ? (count2 + 191 >> 8) : (_min_34));
                    n2 = _max_33 * 28;
                }
                int i = ticket - sb;
                int n = n1 + n2;
                int k2 = i * n2 / n;
                int ph = (i + 1) * n2 / n - k2;
                int e = s;
                int local = i - k2;
                int db = d1_3;
                int fb = f1;
                int bb = b1;
                int cnt = count1;
                int m = 24;
                int block = local / m;
                int m_pair = local - block * m;
                if (ph != 0) {
                    e = s - lag_s;
                    local = k2;
                    db = d2_3;
                    fb = f2;
                    bb = b2;
                    cnt = count2;
                    int _min_35 = ((count2) < (1) ? (count2) : (1));
                    int nb = ((count2 + 191 >> 8) > (_min_35) ? (count2 + 191 >> 8) : (_min_35));
                    m_pair = local / nb;
                    block = local - m_pair * nb;
                }
                int valid = ((cnt - block * 256) < (256) ? (cnt - block * 256) : (256));
                int _min_37 = ((cnt) < (1) ? (cnt) : (1));
                int _max_36 = ((cnt + 191 >> 8) > (_min_37) ? (cnt + 191 >> 8) : (_min_37));
                if (block == _max_36 - 1) {
                    valid = cnt - block * 256;
                }
                if (ph == 0) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    mbarrier_wait(cf_addr + (cst) * 8, _phase_cf);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    unsigned int acc_col = cst * 256;
                    int tail = 0;
                    if (valid > 256) {
                        tail = 1;
                    }
                    #pragma unroll 1
                    for (int qq = 0; qq < (valid + 63) / 64; qq++) {
                        int s0 = (qq - tail) * 64;
                        unsigned int col = acc_col + (unsigned int)s0;
                        if (qq < tail) {
                            s0 = 256;
                            col = (cst ^ 1) * 256;
                        }
                        float alpha = fc1_alpha[e];
                        float norm = norm_const[e];
                        int lane_1 = lane;
                        int a = lane_1 >> 4;
                        int ee = lane_1 >> 2 & 3;
                        int q = lane_1 & 3;
                        alignas(8) float scores[2];
                        scores[0] = fc1_topk_scores[db + block * 256 + s0 + 16 * (2 * a) + 8 * (q >> 1) + 2 * ee + (q & 1)];
                        scores[1] = fc1_topk_scores[db + block * 256 + s0 + 16 * (2 * a + 1) + 8 * (q >> 1) + 2 * ee + (q & 1)];
                        unsigned int sc0 = taddr + (unsigned int)(warp * 32 << 16) + col;
                        alignas(8) float gv[32];
                        alignas(8) float uv[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&gv[0])), "=r"(*reinterpret_cast<uint32_t*>(&gv[1])), "=r"(*reinterpret_cast<uint32_t*>(&gv[2])), "=r"(*reinterpret_cast<uint32_t*>(&gv[3])), "=r"(*reinterpret_cast<uint32_t*>(&gv[4])), "=r"(*reinterpret_cast<uint32_t*>(&gv[5])), "=r"(*reinterpret_cast<uint32_t*>(&gv[6])), "=r"(*reinterpret_cast<uint32_t*>(&gv[7])), "=r"(*reinterpret_cast<uint32_t*>(&gv[8])), "=r"(*reinterpret_cast<uint32_t*>(&gv[9])), "=r"(*reinterpret_cast<uint32_t*>(&gv[10])), "=r"(*reinterpret_cast<uint32_t*>(&gv[11])), "=r"(*reinterpret_cast<uint32_t*>(&gv[12])), "=r"(*reinterpret_cast<uint32_t*>(&gv[13])), "=r"(*reinterpret_cast<uint32_t*>(&gv[14])), "=r"(*reinterpret_cast<uint32_t*>(&gv[15])), "=r"(*reinterpret_cast<uint32_t*>(&gv[16])), "=r"(*reinterpret_cast<uint32_t*>(&gv[17])), "=r"(*reinterpret_cast<uint32_t*>(&gv[18])), "=r"(*reinterpret_cast<uint32_t*>(&gv[19])), "=r"(*reinterpret_cast<uint32_t*>(&gv[20])), "=r"(*reinterpret_cast<uint32_t*>(&gv[21])), "=r"(*reinterpret_cast<uint32_t*>(&gv[22])), "=r"(*reinterpret_cast<uint32_t*>(&gv[23])), "=r"(*reinterpret_cast<uint32_t*>(&gv[24])), "=r"(*reinterpret_cast<uint32_t*>(&gv[25])), "=r"(*reinterpret_cast<uint32_t*>(&gv[26])), "=r"(*reinterpret_cast<uint32_t*>(&gv[27])), "=r"(*reinterpret_cast<uint32_t*>(&gv[28])), "=r"(*reinterpret_cast<uint32_t*>(&gv[29])), "=r"(*reinterpret_cast<uint32_t*>(&gv[30])), "=r"(*reinterpret_cast<uint32_t*>(&gv[31]))
                            : "r"(sc0 + 0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&uv[0])), "=r"(*reinterpret_cast<uint32_t*>(&uv[1])), "=r"(*reinterpret_cast<uint32_t*>(&uv[2])), "=r"(*reinterpret_cast<uint32_t*>(&uv[3])), "=r"(*reinterpret_cast<uint32_t*>(&uv[4])), "=r"(*reinterpret_cast<uint32_t*>(&uv[5])), "=r"(*reinterpret_cast<uint32_t*>(&uv[6])), "=r"(*reinterpret_cast<uint32_t*>(&uv[7])), "=r"(*reinterpret_cast<uint32_t*>(&uv[8])), "=r"(*reinterpret_cast<uint32_t*>(&uv[9])), "=r"(*reinterpret_cast<uint32_t*>(&uv[10])), "=r"(*reinterpret_cast<uint32_t*>(&uv[11])), "=r"(*reinterpret_cast<uint32_t*>(&uv[12])), "=r"(*reinterpret_cast<uint32_t*>(&uv[13])), "=r"(*reinterpret_cast<uint32_t*>(&uv[14])), "=r"(*reinterpret_cast<uint32_t*>(&uv[15])), "=r"(*reinterpret_cast<uint32_t*>(&uv[16])), "=r"(*reinterpret_cast<uint32_t*>(&uv[17])), "=r"(*reinterpret_cast<uint32_t*>(&uv[18])), "=r"(*reinterpret_cast<uint32_t*>(&uv[19])), "=r"(*reinterpret_cast<uint32_t*>(&uv[20])), "=r"(*reinterpret_cast<uint32_t*>(&uv[21])), "=r"(*reinterpret_cast<uint32_t*>(&uv[22])), "=r"(*reinterpret_cast<uint32_t*>(&uv[23])), "=r"(*reinterpret_cast<uint32_t*>(&uv[24])), "=r"(*reinterpret_cast<uint32_t*>(&uv[25])), "=r"(*reinterpret_cast<uint32_t*>(&uv[26])), "=r"(*reinterpret_cast<uint32_t*>(&uv[27])), "=r"(*reinterpret_cast<uint32_t*>(&uv[28])), "=r"(*reinterpret_cast<uint32_t*>(&uv[29])), "=r"(*reinterpret_cast<uint32_t*>(&uv[30])), "=r"(*reinterpret_cast<uint32_t*>(&uv[31]))
                            : "r"(sc0 + 1048576));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        float2 alpha2 = make_float2(alpha, alpha);
                        float2 nl2 = make_float2(-1.442695f, -1.442695f);
                        float2 one2 = make_float2(1.0f, 1.0f);
                        alignas(8) float act[32];
                        float2 _f32x2_mul_a_38 = make_float2(gv[0], gv[1]);
                        float2 ga_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_38), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_39 = make_float2(uv[0], uv[1]);
                        float2 ua_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_39), "l"(*(const unsigned long long*)&alpha2));
                        float g0_0;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_0) : "f"(ga_0.x), "f"(10.0f));
                        float g1_0;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_0) : "f"(ga_0.y), "f"(10.0f));
                        float u0_0;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_0) : "f"(ua_0.x), "f"(10.0f));
                        float u1_0;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_0) : "f"(ua_0.y), "f"(10.0f));
                        float2 g2_0 = make_float2(g0_0, g1_0);
                        float2 t2_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_0) : "l"(*(const unsigned long long*)&g2_0), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_40 = approx_exp2(t2_0.x);
                        float _exp2_41 = approx_exp2(t2_0.y);
                        float2 ex2_0 = add_f32x2_noftz(make_float2(_exp2_40, _exp2_41), one2);
                        float _rcp_42 = approx_rcp(ex2_0.x);
                        float _rcp_43 = approx_rcp(ex2_0.y);
                        float2 sig2_0 = make_float2(_rcp_42, _rcp_43);
                        float2 _f32x2_mul_a_44 = make_float2(u0_0, u1_0);
                        float2 ug2_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_44), "l"(*(const unsigned long long*)&g2_0));
                        float2 act2_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_0) : "l"(*(const unsigned long long*)&ug2_0), "l"(*(const unsigned long long*)&sig2_0));
                        act[0] = act2_0.x;
                        act[1] = act2_0.y;
                        float2 _f32x2_mul_a_45 = make_float2(gv[2], gv[3]);
                        float2 ga_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_45), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_46 = make_float2(uv[2], uv[3]);
                        float2 ua_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_46), "l"(*(const unsigned long long*)&alpha2));
                        float g0_1;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_1) : "f"(ga_1.x), "f"(10.0f));
                        float g1_1;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_1) : "f"(ga_1.y), "f"(10.0f));
                        float u0_1;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_1) : "f"(ua_1.x), "f"(10.0f));
                        float u1_1;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_1) : "f"(ua_1.y), "f"(10.0f));
                        float2 g2_1 = make_float2(g0_1, g1_1);
                        float2 t2_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_1) : "l"(*(const unsigned long long*)&g2_1), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_47 = approx_exp2(t2_1.x);
                        float _exp2_48 = approx_exp2(t2_1.y);
                        float2 ex2_1 = add_f32x2_noftz(make_float2(_exp2_47, _exp2_48), one2);
                        float _rcp_49 = approx_rcp(ex2_1.x);
                        float _rcp_50 = approx_rcp(ex2_1.y);
                        float2 sig2_1 = make_float2(_rcp_49, _rcp_50);
                        float2 _f32x2_mul_a_51 = make_float2(u0_1, u1_1);
                        float2 ug2_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_51), "l"(*(const unsigned long long*)&g2_1));
                        float2 act2_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_1) : "l"(*(const unsigned long long*)&ug2_1), "l"(*(const unsigned long long*)&sig2_1));
                        act[2] = act2_1.x;
                        act[3] = act2_1.y;
                        float2 _f32x2_mul_a_52 = make_float2(gv[4], gv[5]);
                        float2 ga_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_52), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_53 = make_float2(uv[4], uv[5]);
                        float2 ua_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_53), "l"(*(const unsigned long long*)&alpha2));
                        float g0_2;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_2) : "f"(ga_2.x), "f"(10.0f));
                        float g1_2;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_2) : "f"(ga_2.y), "f"(10.0f));
                        float u0_2;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_2) : "f"(ua_2.x), "f"(10.0f));
                        float u1_2;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_2) : "f"(ua_2.y), "f"(10.0f));
                        float2 g2_2 = make_float2(g0_2, g1_2);
                        float2 t2_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_2) : "l"(*(const unsigned long long*)&g2_2), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_54 = approx_exp2(t2_2.x);
                        float _exp2_55 = approx_exp2(t2_2.y);
                        float2 ex2_2 = add_f32x2_noftz(make_float2(_exp2_54, _exp2_55), one2);
                        float _rcp_56 = approx_rcp(ex2_2.x);
                        float _rcp_57 = approx_rcp(ex2_2.y);
                        float2 sig2_2 = make_float2(_rcp_56, _rcp_57);
                        float2 _f32x2_mul_a_58 = make_float2(u0_2, u1_2);
                        float2 ug2_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_58), "l"(*(const unsigned long long*)&g2_2));
                        float2 act2_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_2) : "l"(*(const unsigned long long*)&ug2_2), "l"(*(const unsigned long long*)&sig2_2));
                        act[4] = act2_2.x;
                        act[5] = act2_2.y;
                        float2 _f32x2_mul_a_59 = make_float2(gv[6], gv[7]);
                        float2 ga_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_59), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_60 = make_float2(uv[6], uv[7]);
                        float2 ua_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_60), "l"(*(const unsigned long long*)&alpha2));
                        float g0_3;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_3) : "f"(ga_3.x), "f"(10.0f));
                        float g1_3;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_3) : "f"(ga_3.y), "f"(10.0f));
                        float u0_3;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_3) : "f"(ua_3.x), "f"(10.0f));
                        float u1_3;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_3) : "f"(ua_3.y), "f"(10.0f));
                        float2 g2_3 = make_float2(g0_3, g1_3);
                        float2 t2_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_3) : "l"(*(const unsigned long long*)&g2_3), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_61 = approx_exp2(t2_3.x);
                        float _exp2_62 = approx_exp2(t2_3.y);
                        float2 ex2_3 = add_f32x2_noftz(make_float2(_exp2_61, _exp2_62), one2);
                        float _rcp_63 = approx_rcp(ex2_3.x);
                        float _rcp_64 = approx_rcp(ex2_3.y);
                        float2 sig2_3 = make_float2(_rcp_63, _rcp_64);
                        float2 _f32x2_mul_a_65 = make_float2(u0_3, u1_3);
                        float2 ug2_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_65), "l"(*(const unsigned long long*)&g2_3));
                        float2 act2_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_3) : "l"(*(const unsigned long long*)&ug2_3), "l"(*(const unsigned long long*)&sig2_3));
                        act[6] = act2_3.x;
                        act[7] = act2_3.y;
                        float2 _f32x2_mul_a_66 = make_float2(gv[8], gv[9]);
                        float2 ga_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_66), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_67 = make_float2(uv[8], uv[9]);
                        float2 ua_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_67), "l"(*(const unsigned long long*)&alpha2));
                        float g0_4;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_4) : "f"(ga_4.x), "f"(10.0f));
                        float g1_4;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_4) : "f"(ga_4.y), "f"(10.0f));
                        float u0_4;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_4) : "f"(ua_4.x), "f"(10.0f));
                        float u1_4;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_4) : "f"(ua_4.y), "f"(10.0f));
                        float2 g2_4 = make_float2(g0_4, g1_4);
                        float2 t2_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_4) : "l"(*(const unsigned long long*)&g2_4), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_68 = approx_exp2(t2_4.x);
                        float _exp2_69 = approx_exp2(t2_4.y);
                        float2 ex2_4 = add_f32x2_noftz(make_float2(_exp2_68, _exp2_69), one2);
                        float _rcp_70 = approx_rcp(ex2_4.x);
                        float _rcp_71 = approx_rcp(ex2_4.y);
                        float2 sig2_4 = make_float2(_rcp_70, _rcp_71);
                        float2 _f32x2_mul_a_72 = make_float2(u0_4, u1_4);
                        float2 ug2_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_72), "l"(*(const unsigned long long*)&g2_4));
                        float2 act2_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_4) : "l"(*(const unsigned long long*)&ug2_4), "l"(*(const unsigned long long*)&sig2_4));
                        act[8] = act2_4.x;
                        act[9] = act2_4.y;
                        float2 _f32x2_mul_a_73 = make_float2(gv[10], gv[11]);
                        float2 ga_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_73), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_74 = make_float2(uv[10], uv[11]);
                        float2 ua_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_74), "l"(*(const unsigned long long*)&alpha2));
                        float g0_5;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_5) : "f"(ga_5.x), "f"(10.0f));
                        float g1_5;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_5) : "f"(ga_5.y), "f"(10.0f));
                        float u0_5;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_5) : "f"(ua_5.x), "f"(10.0f));
                        float u1_5;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_5) : "f"(ua_5.y), "f"(10.0f));
                        float2 g2_5 = make_float2(g0_5, g1_5);
                        float2 t2_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_5) : "l"(*(const unsigned long long*)&g2_5), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_75 = approx_exp2(t2_5.x);
                        float _exp2_76 = approx_exp2(t2_5.y);
                        float2 ex2_5 = add_f32x2_noftz(make_float2(_exp2_75, _exp2_76), one2);
                        float _rcp_77 = approx_rcp(ex2_5.x);
                        float _rcp_78 = approx_rcp(ex2_5.y);
                        float2 sig2_5 = make_float2(_rcp_77, _rcp_78);
                        float2 _f32x2_mul_a_79 = make_float2(u0_5, u1_5);
                        float2 ug2_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_79), "l"(*(const unsigned long long*)&g2_5));
                        float2 act2_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_5) : "l"(*(const unsigned long long*)&ug2_5), "l"(*(const unsigned long long*)&sig2_5));
                        act[10] = act2_5.x;
                        act[11] = act2_5.y;
                        float2 _f32x2_mul_a_80 = make_float2(gv[12], gv[13]);
                        float2 ga_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_80), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_81 = make_float2(uv[12], uv[13]);
                        float2 ua_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_81), "l"(*(const unsigned long long*)&alpha2));
                        float g0_6;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_6) : "f"(ga_6.x), "f"(10.0f));
                        float g1_6;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_6) : "f"(ga_6.y), "f"(10.0f));
                        float u0_6;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_6) : "f"(ua_6.x), "f"(10.0f));
                        float u1_6;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_6) : "f"(ua_6.y), "f"(10.0f));
                        float2 g2_6 = make_float2(g0_6, g1_6);
                        float2 t2_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_6) : "l"(*(const unsigned long long*)&g2_6), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_82 = approx_exp2(t2_6.x);
                        float _exp2_83 = approx_exp2(t2_6.y);
                        float2 ex2_6 = add_f32x2_noftz(make_float2(_exp2_82, _exp2_83), one2);
                        float _rcp_84 = approx_rcp(ex2_6.x);
                        float _rcp_85 = approx_rcp(ex2_6.y);
                        float2 sig2_6 = make_float2(_rcp_84, _rcp_85);
                        float2 _f32x2_mul_a_86 = make_float2(u0_6, u1_6);
                        float2 ug2_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_86), "l"(*(const unsigned long long*)&g2_6));
                        float2 act2_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_6) : "l"(*(const unsigned long long*)&ug2_6), "l"(*(const unsigned long long*)&sig2_6));
                        act[12] = act2_6.x;
                        act[13] = act2_6.y;
                        float2 _f32x2_mul_a_87 = make_float2(gv[14], gv[15]);
                        float2 ga_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_87), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_88 = make_float2(uv[14], uv[15]);
                        float2 ua_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_88), "l"(*(const unsigned long long*)&alpha2));
                        float g0_7;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_7) : "f"(ga_7.x), "f"(10.0f));
                        float g1_7;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_7) : "f"(ga_7.y), "f"(10.0f));
                        float u0_7;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_7) : "f"(ua_7.x), "f"(10.0f));
                        float u1_7;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_7) : "f"(ua_7.y), "f"(10.0f));
                        float2 g2_7 = make_float2(g0_7, g1_7);
                        float2 t2_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_7) : "l"(*(const unsigned long long*)&g2_7), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_89 = approx_exp2(t2_7.x);
                        float _exp2_90 = approx_exp2(t2_7.y);
                        float2 ex2_7 = add_f32x2_noftz(make_float2(_exp2_89, _exp2_90), one2);
                        float _rcp_91 = approx_rcp(ex2_7.x);
                        float _rcp_92 = approx_rcp(ex2_7.y);
                        float2 sig2_7 = make_float2(_rcp_91, _rcp_92);
                        float2 _f32x2_mul_a_93 = make_float2(u0_7, u1_7);
                        float2 ug2_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_93), "l"(*(const unsigned long long*)&g2_7));
                        float2 act2_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_7) : "l"(*(const unsigned long long*)&ug2_7), "l"(*(const unsigned long long*)&sig2_7));
                        act[14] = act2_7.x;
                        act[15] = act2_7.y;
                        float2 _f32x2_mul_a_94 = make_float2(gv[16], gv[17]);
                        float2 ga_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_94), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_95 = make_float2(uv[16], uv[17]);
                        float2 ua_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_95), "l"(*(const unsigned long long*)&alpha2));
                        float g0_8;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_8) : "f"(ga_8.x), "f"(10.0f));
                        float g1_8;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_8) : "f"(ga_8.y), "f"(10.0f));
                        float u0_8;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_8) : "f"(ua_8.x), "f"(10.0f));
                        float u1_8;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_8) : "f"(ua_8.y), "f"(10.0f));
                        float2 g2_8 = make_float2(g0_8, g1_8);
                        float2 t2_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_8) : "l"(*(const unsigned long long*)&g2_8), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_96 = approx_exp2(t2_8.x);
                        float _exp2_97 = approx_exp2(t2_8.y);
                        float2 ex2_8 = add_f32x2_noftz(make_float2(_exp2_96, _exp2_97), one2);
                        float _rcp_98 = approx_rcp(ex2_8.x);
                        float _rcp_99 = approx_rcp(ex2_8.y);
                        float2 sig2_8 = make_float2(_rcp_98, _rcp_99);
                        float2 _f32x2_mul_a_100 = make_float2(u0_8, u1_8);
                        float2 ug2_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_100), "l"(*(const unsigned long long*)&g2_8));
                        float2 act2_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_8) : "l"(*(const unsigned long long*)&ug2_8), "l"(*(const unsigned long long*)&sig2_8));
                        act[16] = act2_8.x;
                        act[17] = act2_8.y;
                        float2 _f32x2_mul_a_101 = make_float2(gv[18], gv[19]);
                        float2 ga_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_101), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_102 = make_float2(uv[18], uv[19]);
                        float2 ua_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_102), "l"(*(const unsigned long long*)&alpha2));
                        float g0_9;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_9) : "f"(ga_9.x), "f"(10.0f));
                        float g1_9;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_9) : "f"(ga_9.y), "f"(10.0f));
                        float u0_9;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_9) : "f"(ua_9.x), "f"(10.0f));
                        float u1_9;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_9) : "f"(ua_9.y), "f"(10.0f));
                        float2 g2_9 = make_float2(g0_9, g1_9);
                        float2 t2_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_9) : "l"(*(const unsigned long long*)&g2_9), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_103 = approx_exp2(t2_9.x);
                        float _exp2_104 = approx_exp2(t2_9.y);
                        float2 ex2_9 = add_f32x2_noftz(make_float2(_exp2_103, _exp2_104), one2);
                        float _rcp_105 = approx_rcp(ex2_9.x);
                        float _rcp_106 = approx_rcp(ex2_9.y);
                        float2 sig2_9 = make_float2(_rcp_105, _rcp_106);
                        float2 _f32x2_mul_a_107 = make_float2(u0_9, u1_9);
                        float2 ug2_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_107), "l"(*(const unsigned long long*)&g2_9));
                        float2 act2_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_9) : "l"(*(const unsigned long long*)&ug2_9), "l"(*(const unsigned long long*)&sig2_9));
                        act[18] = act2_9.x;
                        act[19] = act2_9.y;
                        float2 _f32x2_mul_a_108 = make_float2(gv[20], gv[21]);
                        float2 ga_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_108), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_109 = make_float2(uv[20], uv[21]);
                        float2 ua_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_109), "l"(*(const unsigned long long*)&alpha2));
                        float g0_10;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_10) : "f"(ga_10.x), "f"(10.0f));
                        float g1_10;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_10) : "f"(ga_10.y), "f"(10.0f));
                        float u0_10;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_10) : "f"(ua_10.x), "f"(10.0f));
                        float u1_10;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_10) : "f"(ua_10.y), "f"(10.0f));
                        float2 g2_10 = make_float2(g0_10, g1_10);
                        float2 t2_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_10) : "l"(*(const unsigned long long*)&g2_10), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_110 = approx_exp2(t2_10.x);
                        float _exp2_111 = approx_exp2(t2_10.y);
                        float2 ex2_10 = add_f32x2_noftz(make_float2(_exp2_110, _exp2_111), one2);
                        float _rcp_112 = approx_rcp(ex2_10.x);
                        float _rcp_113 = approx_rcp(ex2_10.y);
                        float2 sig2_10 = make_float2(_rcp_112, _rcp_113);
                        float2 _f32x2_mul_a_114 = make_float2(u0_10, u1_10);
                        float2 ug2_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_114), "l"(*(const unsigned long long*)&g2_10));
                        float2 act2_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_10) : "l"(*(const unsigned long long*)&ug2_10), "l"(*(const unsigned long long*)&sig2_10));
                        act[20] = act2_10.x;
                        act[21] = act2_10.y;
                        float2 _f32x2_mul_a_115 = make_float2(gv[22], gv[23]);
                        float2 ga_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_115), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_116 = make_float2(uv[22], uv[23]);
                        float2 ua_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_116), "l"(*(const unsigned long long*)&alpha2));
                        float g0_11;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_11) : "f"(ga_11.x), "f"(10.0f));
                        float g1_11;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_11) : "f"(ga_11.y), "f"(10.0f));
                        float u0_11;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_11) : "f"(ua_11.x), "f"(10.0f));
                        float u1_11;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_11) : "f"(ua_11.y), "f"(10.0f));
                        float2 g2_11 = make_float2(g0_11, g1_11);
                        float2 t2_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_11) : "l"(*(const unsigned long long*)&g2_11), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_117 = approx_exp2(t2_11.x);
                        float _exp2_118 = approx_exp2(t2_11.y);
                        float2 ex2_11 = add_f32x2_noftz(make_float2(_exp2_117, _exp2_118), one2);
                        float _rcp_119 = approx_rcp(ex2_11.x);
                        float _rcp_120 = approx_rcp(ex2_11.y);
                        float2 sig2_11 = make_float2(_rcp_119, _rcp_120);
                        float2 _f32x2_mul_a_121 = make_float2(u0_11, u1_11);
                        float2 ug2_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_121), "l"(*(const unsigned long long*)&g2_11));
                        float2 act2_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_11) : "l"(*(const unsigned long long*)&ug2_11), "l"(*(const unsigned long long*)&sig2_11));
                        act[22] = act2_11.x;
                        act[23] = act2_11.y;
                        float2 _f32x2_mul_a_122 = make_float2(gv[24], gv[25]);
                        float2 ga_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_122), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_123 = make_float2(uv[24], uv[25]);
                        float2 ua_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_123), "l"(*(const unsigned long long*)&alpha2));
                        float g0_12;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_12) : "f"(ga_12.x), "f"(10.0f));
                        float g1_12;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_12) : "f"(ga_12.y), "f"(10.0f));
                        float u0_12;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_12) : "f"(ua_12.x), "f"(10.0f));
                        float u1_12;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_12) : "f"(ua_12.y), "f"(10.0f));
                        float2 g2_12 = make_float2(g0_12, g1_12);
                        float2 t2_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_12) : "l"(*(const unsigned long long*)&g2_12), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_124 = approx_exp2(t2_12.x);
                        float _exp2_125 = approx_exp2(t2_12.y);
                        float2 ex2_12 = add_f32x2_noftz(make_float2(_exp2_124, _exp2_125), one2);
                        float _rcp_126 = approx_rcp(ex2_12.x);
                        float _rcp_127 = approx_rcp(ex2_12.y);
                        float2 sig2_12 = make_float2(_rcp_126, _rcp_127);
                        float2 _f32x2_mul_a_128 = make_float2(u0_12, u1_12);
                        float2 ug2_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_128), "l"(*(const unsigned long long*)&g2_12));
                        float2 act2_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_12) : "l"(*(const unsigned long long*)&ug2_12), "l"(*(const unsigned long long*)&sig2_12));
                        act[24] = act2_12.x;
                        act[25] = act2_12.y;
                        float2 _f32x2_mul_a_129 = make_float2(gv[26], gv[27]);
                        float2 ga_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_129), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_130 = make_float2(uv[26], uv[27]);
                        float2 ua_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_130), "l"(*(const unsigned long long*)&alpha2));
                        float g0_13;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_13) : "f"(ga_13.x), "f"(10.0f));
                        float g1_13;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_13) : "f"(ga_13.y), "f"(10.0f));
                        float u0_13;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_13) : "f"(ua_13.x), "f"(10.0f));
                        float u1_13;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_13) : "f"(ua_13.y), "f"(10.0f));
                        float2 g2_13 = make_float2(g0_13, g1_13);
                        float2 t2_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_13) : "l"(*(const unsigned long long*)&g2_13), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_131 = approx_exp2(t2_13.x);
                        float _exp2_132 = approx_exp2(t2_13.y);
                        float2 ex2_13 = add_f32x2_noftz(make_float2(_exp2_131, _exp2_132), one2);
                        float _rcp_133 = approx_rcp(ex2_13.x);
                        float _rcp_134 = approx_rcp(ex2_13.y);
                        float2 sig2_13 = make_float2(_rcp_133, _rcp_134);
                        float2 _f32x2_mul_a_135 = make_float2(u0_13, u1_13);
                        float2 ug2_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_135), "l"(*(const unsigned long long*)&g2_13));
                        float2 act2_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_13) : "l"(*(const unsigned long long*)&ug2_13), "l"(*(const unsigned long long*)&sig2_13));
                        act[26] = act2_13.x;
                        act[27] = act2_13.y;
                        float2 _f32x2_mul_a_136 = make_float2(gv[28], gv[29]);
                        float2 ga_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_136), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_137 = make_float2(uv[28], uv[29]);
                        float2 ua_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_137), "l"(*(const unsigned long long*)&alpha2));
                        float g0_14;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_14) : "f"(ga_14.x), "f"(10.0f));
                        float g1_14;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_14) : "f"(ga_14.y), "f"(10.0f));
                        float u0_14;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_14) : "f"(ua_14.x), "f"(10.0f));
                        float u1_14;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_14) : "f"(ua_14.y), "f"(10.0f));
                        float2 g2_14 = make_float2(g0_14, g1_14);
                        float2 t2_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_14) : "l"(*(const unsigned long long*)&g2_14), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_138 = approx_exp2(t2_14.x);
                        float _exp2_139 = approx_exp2(t2_14.y);
                        float2 ex2_14 = add_f32x2_noftz(make_float2(_exp2_138, _exp2_139), one2);
                        float _rcp_140 = approx_rcp(ex2_14.x);
                        float _rcp_141 = approx_rcp(ex2_14.y);
                        float2 sig2_14 = make_float2(_rcp_140, _rcp_141);
                        float2 _f32x2_mul_a_142 = make_float2(u0_14, u1_14);
                        float2 ug2_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_142), "l"(*(const unsigned long long*)&g2_14));
                        float2 act2_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_14) : "l"(*(const unsigned long long*)&ug2_14), "l"(*(const unsigned long long*)&sig2_14));
                        act[28] = act2_14.x;
                        act[29] = act2_14.y;
                        float2 _f32x2_mul_a_143 = make_float2(gv[30], gv[31]);
                        float2 ga_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ga_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_143), "l"(*(const unsigned long long*)&alpha2));
                        float2 _f32x2_mul_a_144 = make_float2(uv[30], uv[31]);
                        float2 ua_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ua_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_144), "l"(*(const unsigned long long*)&alpha2));
                        float g0_15;
                        asm("min.f32 %0, %1, %2;" : "=f"(g0_15) : "f"(ga_15.x), "f"(10.0f));
                        float g1_15;
                        asm("min.f32 %0, %1, %2;" : "=f"(g1_15) : "f"(ga_15.y), "f"(10.0f));
                        float u0_15;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u0_15) : "f"(ua_15.x), "f"(10.0f));
                        float u1_15;
                        asm("min.xorsign.abs.f32 %0, %1, %2;" : "=f"(u1_15) : "f"(ua_15.y), "f"(10.0f));
                        float2 g2_15 = make_float2(g0_15, g1_15);
                        float2 t2_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&t2_15) : "l"(*(const unsigned long long*)&g2_15), "l"(*(const unsigned long long*)&nl2));
                        float _exp2_145 = approx_exp2(t2_15.x);
                        float _exp2_146 = approx_exp2(t2_15.y);
                        float2 ex2_15 = add_f32x2_noftz(make_float2(_exp2_145, _exp2_146), one2);
                        float _rcp_147 = approx_rcp(ex2_15.x);
                        float _rcp_148 = approx_rcp(ex2_15.y);
                        float2 sig2_15 = make_float2(_rcp_147, _rcp_148);
                        float2 _f32x2_mul_a_149 = make_float2(u0_15, u1_15);
                        float2 ug2_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&ug2_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_149), "l"(*(const unsigned long long*)&g2_15));
                        float2 act2_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&act2_15) : "l"(*(const unsigned long long*)&ug2_15), "l"(*(const unsigned long long*)&sig2_15));
                        act[30] = act2_15.x;
                        act[31] = act2_15.y;
                        int w1 = lane_1 >> 2 & 1;
                        alignas(8) float st1[32];
                        st1[0] = act[0];
                        if (w1 != 0) {
                            st1[0] = act[16];
                        }
                        st1[1] = act[2];
                        if (w1 != 0) {
                            st1[1] = act[18];
                        }
                        st1[2] = act[1];
                        if (w1 != 0) {
                            st1[2] = act[17];
                        }
                        st1[3] = act[3];
                        if (w1 != 0) {
                            st1[3] = act[19];
                        }
                        st1[4] = act[4];
                        if (w1 != 0) {
                            st1[4] = act[20];
                        }
                        st1[5] = act[6];
                        if (w1 != 0) {
                            st1[5] = act[22];
                        }
                        st1[6] = act[5];
                        if (w1 != 0) {
                            st1[6] = act[21];
                        }
                        st1[7] = act[7];
                        if (w1 != 0) {
                            st1[7] = act[23];
                        }
                        st1[8] = act[8];
                        if (w1 != 0) {
                            st1[8] = act[24];
                        }
                        st1[9] = act[10];
                        if (w1 != 0) {
                            st1[9] = act[26];
                        }
                        st1[10] = act[9];
                        if (w1 != 0) {
                            st1[10] = act[25];
                        }
                        st1[11] = act[11];
                        if (w1 != 0) {
                            st1[11] = act[27];
                        }
                        st1[12] = act[12];
                        if (w1 != 0) {
                            st1[12] = act[28];
                        }
                        st1[13] = act[14];
                        if (w1 != 0) {
                            st1[13] = act[30];
                        }
                        st1[14] = act[13];
                        if (w1 != 0) {
                            st1[14] = act[29];
                        }
                        st1[15] = act[15];
                        if (w1 != 0) {
                            st1[15] = act[31];
                        }
                        st1[16] = act[16];
                        if (w1 != 0) {
                            st1[16] = act[0];
                        }
                        st1[17] = act[18];
                        if (w1 != 0) {
                            st1[17] = act[2];
                        }
                        st1[18] = act[17];
                        if (w1 != 0) {
                            st1[18] = act[1];
                        }
                        st1[19] = act[19];
                        if (w1 != 0) {
                            st1[19] = act[3];
                        }
                        st1[20] = act[20];
                        if (w1 != 0) {
                            st1[20] = act[4];
                        }
                        st1[21] = act[22];
                        if (w1 != 0) {
                            st1[21] = act[6];
                        }
                        st1[22] = act[21];
                        if (w1 != 0) {
                            st1[22] = act[5];
                        }
                        st1[23] = act[23];
                        if (w1 != 0) {
                            st1[23] = act[7];
                        }
                        st1[24] = act[24];
                        if (w1 != 0) {
                            st1[24] = act[8];
                        }
                        st1[25] = act[26];
                        if (w1 != 0) {
                            st1[25] = act[10];
                        }
                        st1[26] = act[25];
                        if (w1 != 0) {
                            st1[26] = act[9];
                        }
                        st1[27] = act[27];
                        if (w1 != 0) {
                            st1[27] = act[11];
                        }
                        st1[28] = act[28];
                        if (w1 != 0) {
                            st1[28] = act[12];
                        }
                        st1[29] = act[30];
                        if (w1 != 0) {
                            st1[29] = act[14];
                        }
                        st1[30] = act[29];
                        if (w1 != 0) {
                            st1[30] = act[13];
                        }
                        st1[31] = act[31];
                        if (w1 != 0) {
                            st1[31] = act[15];
                        }
                        tmem_st_x32_f32(sc0, st1);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        alignas(8) float h0[16];
                        alignas(8) float h1[16];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&h0[0])), "=r"(*reinterpret_cast<uint32_t*>(&h0[1])), "=r"(*reinterpret_cast<uint32_t*>(&h0[2])), "=r"(*reinterpret_cast<uint32_t*>(&h0[3])), "=r"(*reinterpret_cast<uint32_t*>(&h0[4])), "=r"(*reinterpret_cast<uint32_t*>(&h0[5])), "=r"(*reinterpret_cast<uint32_t*>(&h0[6])), "=r"(*reinterpret_cast<uint32_t*>(&h0[7])), "=r"(*reinterpret_cast<uint32_t*>(&h0[8])), "=r"(*reinterpret_cast<uint32_t*>(&h0[9])), "=r"(*reinterpret_cast<uint32_t*>(&h0[10])), "=r"(*reinterpret_cast<uint32_t*>(&h0[11])), "=r"(*reinterpret_cast<uint32_t*>(&h0[12])), "=r"(*reinterpret_cast<uint32_t*>(&h0[13])), "=r"(*reinterpret_cast<uint32_t*>(&h0[14])), "=r"(*reinterpret_cast<uint32_t*>(&h0[15]))
                            : "r"(sc0 + 0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x4.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&h1[0])), "=r"(*reinterpret_cast<uint32_t*>(&h1[1])), "=r"(*reinterpret_cast<uint32_t*>(&h1[2])), "=r"(*reinterpret_cast<uint32_t*>(&h1[3])), "=r"(*reinterpret_cast<uint32_t*>(&h1[4])), "=r"(*reinterpret_cast<uint32_t*>(&h1[5])), "=r"(*reinterpret_cast<uint32_t*>(&h1[6])), "=r"(*reinterpret_cast<uint32_t*>(&h1[7])), "=r"(*reinterpret_cast<uint32_t*>(&h1[8])), "=r"(*reinterpret_cast<uint32_t*>(&h1[9])), "=r"(*reinterpret_cast<uint32_t*>(&h1[10])), "=r"(*reinterpret_cast<uint32_t*>(&h1[11])), "=r"(*reinterpret_cast<uint32_t*>(&h1[12])), "=r"(*reinterpret_cast<uint32_t*>(&h1[13])), "=r"(*reinterpret_cast<uint32_t*>(&h1[14])), "=r"(*reinterpret_cast<uint32_t*>(&h1[15]))
                            : "r"(sc0 + 1048576));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        alignas(8) float st2[16];
                        st2[0] = h0[8];
                        st2[1] = h0[9];
                        st2[2] = h0[10];
                        st2[3] = h0[11];
                        st2[4] = h1[8];
                        st2[5] = h1[9];
                        st2[6] = h1[10];
                        st2[7] = h1[11];
                        st2[8] = h0[12];
                        st2[9] = h0[13];
                        st2[10] = h0[14];
                        st2[11] = h0[15];
                        st2[12] = h1[12];
                        st2[13] = h1[13];
                        st2[14] = h1[14];
                        st2[15] = h1[15];
                        tmem_st_x16_f32(sc0 + 32, st2);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        alignas(8) float rhi[16];
                        alignas(8) float rlo[16];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16], 16;"
                            : "=r"(*reinterpret_cast<uint32_t*>(&rhi[0])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[1])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[2])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[3])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[4])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[5])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[6])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[7])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[8])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[9])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[10])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[11])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[12])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[13])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[14])), "=r"(*reinterpret_cast<uint32_t*>(&rhi[15]))
                            : "r"(sc0 + (unsigned int)((16 << 16) + 32)));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x32bx2.x16.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16], 16;"
                            : "=r"(*reinterpret_cast<uint32_t*>(&rlo[0])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[1])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[2])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[3])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[4])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[5])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[6])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[7])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[8])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[9])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[10])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[11])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[12])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[13])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[14])), "=r"(*reinterpret_cast<uint32_t*>(&rlo[15]))
                            : "r"(sc0 + 16));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        int m_cta = m_pair * 2 + cta;
                        int sf_col = m_cta * 4 + warp;
                        mbarrier_wait(sempty_addr + (sst) * 8, _phase_sempty);
                        int tok_0 = 16 * (2 * a) + 8 * (q >> 1) + 2 * ee + (q & 1);
                        alignas(8) float x_0[16];
                        float own_0 = h0[0];
                        float other_0 = rhi[0];
                        if (a != 0) {
                            other_0 = rlo[0];
                        }
                        x_0[0] = own_0;
                        if (a != 0) {
                            x_0[0] = other_0;
                        }
                        float own_1 = h0[0];
                        float other_1 = rhi[0];
                        if (a != 0) {
                            other_1 = rlo[0];
                        }
                        x_0[1] = own_1;
                        if (a != 1) {
                            x_0[1] = other_1;
                        }
                        float own_2 = h0[2];
                        float other_2 = rhi[2];
                        if (a != 0) {
                            other_2 = rlo[2];
                        }
                        x_0[2] = own_2;
                        if (a != 0) {
                            x_0[2] = other_2;
                        }
                        float own_3 = h0[2];
                        float other_3 = rhi[2];
                        if (a != 0) {
                            other_3 = rlo[2];
                        }
                        x_0[3] = own_3;
                        if (a != 1) {
                            x_0[3] = other_3;
                        }
                        float own_4 = h1[0];
                        float other_4 = rhi[4];
                        if (a != 0) {
                            other_4 = rlo[4];
                        }
                        x_0[4] = own_4;
                        if (a != 0) {
                            x_0[4] = other_4;
                        }
                        float own_5 = h1[0];
                        float other_5 = rhi[4];
                        if (a != 0) {
                            other_5 = rlo[4];
                        }
                        x_0[5] = own_5;
                        if (a != 1) {
                            x_0[5] = other_5;
                        }
                        float own_6 = h1[2];
                        float other_6 = rhi[6];
                        if (a != 0) {
                            other_6 = rlo[6];
                        }
                        x_0[6] = own_6;
                        if (a != 0) {
                            x_0[6] = other_6;
                        }
                        float own_7 = h1[2];
                        float other_7 = rhi[6];
                        if (a != 0) {
                            other_7 = rlo[6];
                        }
                        x_0[7] = own_7;
                        if (a != 1) {
                            x_0[7] = other_7;
                        }
                        float own_8 = h0[1];
                        float other_8 = rhi[1];
                        if (a != 0) {
                            other_8 = rlo[1];
                        }
                        x_0[8] = own_8;
                        if (a != 0) {
                            x_0[8] = other_8;
                        }
                        float own_9 = h0[1];
                        float other_9 = rhi[1];
                        if (a != 0) {
                            other_9 = rlo[1];
                        }
                        x_0[9] = own_9;
                        if (a != 1) {
                            x_0[9] = other_9;
                        }
                        float own_10 = h0[3];
                        float other_10 = rhi[3];
                        if (a != 0) {
                            other_10 = rlo[3];
                        }
                        x_0[10] = own_10;
                        if (a != 0) {
                            x_0[10] = other_10;
                        }
                        float own_11 = h0[3];
                        float other_11 = rhi[3];
                        if (a != 0) {
                            other_11 = rlo[3];
                        }
                        x_0[11] = own_11;
                        if (a != 1) {
                            x_0[11] = other_11;
                        }
                        float own_12 = h1[1];
                        float other_12 = rhi[5];
                        if (a != 0) {
                            other_12 = rlo[5];
                        }
                        x_0[12] = own_12;
                        if (a != 0) {
                            x_0[12] = other_12;
                        }
                        float own_13 = h1[1];
                        float other_13 = rhi[5];
                        if (a != 0) {
                            other_13 = rlo[5];
                        }
                        x_0[13] = own_13;
                        if (a != 1) {
                            x_0[13] = other_13;
                        }
                        float own_14 = h1[3];
                        float other_14 = rhi[7];
                        if (a != 0) {
                            other_14 = rlo[7];
                        }
                        x_0[14] = own_14;
                        if (a != 0) {
                            x_0[14] = other_14;
                        }
                        float own_15 = h1[3];
                        float other_15 = rhi[7];
                        if (a != 0) {
                            other_15 = rlo[7];
                        }
                        x_0[15] = own_15;
                        if (a != 1) {
                            x_0[15] = other_15;
                        }
                        float2 sc2_0 = make_float2(scores[0], scores[0]);
                        float2 _f32x2_mul_a_150 = make_float2(x_0[0], x_0[1]);
                        float2 xs_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_150), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[0] = xs_0.x;
                        x_0[1] = xs_0.y;
                        float2 _f32x2_mul_a_151 = make_float2(x_0[2], x_0[3]);
                        float2 xs_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_151), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[2] = xs_1.x;
                        x_0[3] = xs_1.y;
                        float2 _f32x2_mul_a_152 = make_float2(x_0[4], x_0[5]);
                        float2 xs_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_152), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[4] = xs_2.x;
                        x_0[5] = xs_2.y;
                        float2 _f32x2_mul_a_153 = make_float2(x_0[6], x_0[7]);
                        float2 xs_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_153), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[6] = xs_3.x;
                        x_0[7] = xs_3.y;
                        float2 _f32x2_mul_a_154 = make_float2(x_0[8], x_0[9]);
                        float2 xs_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_154), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[8] = xs_4.x;
                        x_0[9] = xs_4.y;
                        float2 _f32x2_mul_a_155 = make_float2(x_0[10], x_0[11]);
                        float2 xs_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_155), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[10] = xs_5.x;
                        x_0[11] = xs_5.y;
                        float2 _f32x2_mul_a_156 = make_float2(x_0[12], x_0[13]);
                        float2 xs_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_156), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[12] = xs_6.x;
                        x_0[13] = xs_6.y;
                        float2 _f32x2_mul_a_157 = make_float2(x_0[14], x_0[15]);
                        float2 xs_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_157), "l"(*(const unsigned long long*)&sc2_0));
                        x_0[14] = xs_7.x;
                        x_0[15] = xs_7.y;
                        float amax_0 = x_0[0];
                        float _max_158;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_158) : "f"(amax_0), "f"(x_0[1]));
                        amax_0 = _max_158;
                        float _max_159;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_159) : "f"(amax_0), "f"(x_0[2]));
                        amax_0 = _max_159;
                        float _max_160;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_160) : "f"(amax_0), "f"(x_0[3]));
                        amax_0 = _max_160;
                        float _max_161;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_161) : "f"(amax_0), "f"(x_0[4]));
                        amax_0 = _max_161;
                        float _max_162;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_162) : "f"(amax_0), "f"(x_0[5]));
                        amax_0 = _max_162;
                        float _max_163;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_163) : "f"(amax_0), "f"(x_0[6]));
                        amax_0 = _max_163;
                        float _max_164;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_164) : "f"(amax_0), "f"(x_0[7]));
                        amax_0 = _max_164;
                        float _max_165;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_165) : "f"(amax_0), "f"(x_0[8]));
                        amax_0 = _max_165;
                        float _max_166;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_166) : "f"(amax_0), "f"(x_0[9]));
                        amax_0 = _max_166;
                        float _max_167;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_167) : "f"(amax_0), "f"(x_0[10]));
                        amax_0 = _max_167;
                        float _max_168;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_168) : "f"(amax_0), "f"(x_0[11]));
                        amax_0 = _max_168;
                        float _max_169;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_169) : "f"(amax_0), "f"(x_0[12]));
                        amax_0 = _max_169;
                        float _max_170;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_170) : "f"(amax_0), "f"(x_0[13]));
                        amax_0 = _max_170;
                        float _max_171;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_171) : "f"(amax_0), "f"(x_0[14]));
                        amax_0 = _max_171;
                        float _max_172;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_172) : "f"(amax_0), "f"(x_0[15]));
                        amax_0 = _max_172;
                        float amax_mag_0 = __uint_as_float(__as_u32(amax_0) & 2147483647);
                        float sfc_0;
                        asm("mul.rn.f32 %0, %1, %2;" : "=f"(sfc_0) : "f"(norm), "f"(mul_f32_rn_noftz(amax_mag_0, 0.16666667f)));
                        uint16_t sf_pair_0;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(sf_pair_0) : "f"(0.0f), "f"(sfc_0));
                        unsigned int sf_byte_0 = (unsigned int)sf_pair_0 & 255;
                        uint32_t sf_f16_0;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sf_f16_0) : "h"((uint16_t)((uint16_t)sf_byte_0)));
                        float sf_rt_0;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(sf_rt_0) : "h"((uint16_t)(sf_f16_0)));
                        float _rcp_173 = approx_rcp(sf_rt_0);
                        float enc_0;
                        asm("min.f32 %0, %1, %2;" : "=f"(enc_0) : "f"(mul_f32_rn_noftz(norm, _rcp_173)), "f"(3.4028235e+38f));
                        float mask_0;
                        asm("min.f32 %0, %1, %2;" : "=f"(mask_0) : "f"(mul_f32_rn_noftz(sf_rt_0, 1e+30f)), "f"(1.0f));
                        float enc_m_0;
                        asm("mul.rn.f32 %0, %1, %2;" : "=f"(enc_m_0) : "f"(enc_0), "f"(mask_0));
                        float2 em2_0 = make_float2(enc_m_0, enc_m_0);
                        float2 _f32x2_mul_a_174 = make_float2(x_0[0], x_0[1]);
                        float2 xe_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_174), "l"(*(const unsigned long long*)&em2_0));
                        x_0[0] = xe_0.x;
                        x_0[1] = xe_0.y;
                        float2 _f32x2_mul_a_175 = make_float2(x_0[2], x_0[3]);
                        float2 xe_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_175), "l"(*(const unsigned long long*)&em2_0));
                        x_0[2] = xe_1.x;
                        x_0[3] = xe_1.y;
                        float2 _f32x2_mul_a_176 = make_float2(x_0[4], x_0[5]);
                        float2 xe_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_176), "l"(*(const unsigned long long*)&em2_0));
                        x_0[4] = xe_2.x;
                        x_0[5] = xe_2.y;
                        float2 _f32x2_mul_a_177 = make_float2(x_0[6], x_0[7]);
                        float2 xe_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_177), "l"(*(const unsigned long long*)&em2_0));
                        x_0[6] = xe_3.x;
                        x_0[7] = xe_3.y;
                        float2 _f32x2_mul_a_178 = make_float2(x_0[8], x_0[9]);
                        float2 xe_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_178), "l"(*(const unsigned long long*)&em2_0));
                        x_0[8] = xe_4.x;
                        x_0[9] = xe_4.y;
                        float2 _f32x2_mul_a_179 = make_float2(x_0[10], x_0[11]);
                        float2 xe_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_179), "l"(*(const unsigned long long*)&em2_0));
                        x_0[10] = xe_5.x;
                        x_0[11] = xe_5.y;
                        float2 _f32x2_mul_a_180 = make_float2(x_0[12], x_0[13]);
                        float2 xe_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_180), "l"(*(const unsigned long long*)&em2_0));
                        x_0[12] = xe_6.x;
                        x_0[13] = xe_6.y;
                        float2 _f32x2_mul_a_181 = make_float2(x_0[14], x_0[15]);
                        float2 xe_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_181), "l"(*(const unsigned long long*)&em2_0));
                        x_0[14] = xe_7.x;
                        x_0[15] = xe_7.y;
                        alignas(8) unsigned int packed_0[2];
                        asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(packed_0[0]) : "f"(x_0[0]), "f"(x_0[1]), "f"(x_0[2]), "f"(x_0[3]), "f"(x_0[4]), "f"(x_0[5]), "f"(x_0[6]), "f"(x_0[7]));
                        asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(packed_0[1]) : "f"(x_0[8]), "f"(x_0[9]), "f"(x_0[10]), "f"(x_0[11]), "f"(x_0[12]), "f"(x_0[13]), "f"(x_0[14]), "f"(x_0[15]));
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sm_fc1_addr + sst * 2048 + (unsigned int)(tok_0 * 32 + warp * 8)), "r"(packed_0[0]), "r"(packed_0[1]) : "memory");
                        int sf_row_0 = fb + block * 256 + s0 + tok_0;
                        int sf_offset_0 = ((sf_row_0 >> 7) * 48 + (sf_col >> 2)) * 512 + (sf_row_0 & 31) * 16 + (sf_row_0 >> 5 & 3) * 4 + (sf_col & 3);
                        fc1_out_sf[sf_offset_0] = (uint8_t)sf_byte_0;
                        int tok_1 = 16 * (2 * a + 1) + 8 * (q >> 1) + 2 * ee + (q & 1);
                        alignas(8) float x_1[16];
                        float own_16 = h0[4];
                        float other_16 = rhi[8];
                        if (a != 0) {
                            other_16 = rlo[8];
                        }
                        x_1[0] = own_16;
                        if (a != 0) {
                            x_1[0] = other_16;
                        }
                        float own_17 = h0[4];
                        float other_17 = rhi[8];
                        if (a != 0) {
                            other_17 = rlo[8];
                        }
                        x_1[1] = own_17;
                        if (a != 1) {
                            x_1[1] = other_17;
                        }
                        float own_18 = h0[6];
                        float other_18 = rhi[10];
                        if (a != 0) {
                            other_18 = rlo[10];
                        }
                        x_1[2] = own_18;
                        if (a != 0) {
                            x_1[2] = other_18;
                        }
                        float own_19 = h0[6];
                        float other_19 = rhi[10];
                        if (a != 0) {
                            other_19 = rlo[10];
                        }
                        x_1[3] = own_19;
                        if (a != 1) {
                            x_1[3] = other_19;
                        }
                        float own_20 = h1[4];
                        float other_20 = rhi[12];
                        if (a != 0) {
                            other_20 = rlo[12];
                        }
                        x_1[4] = own_20;
                        if (a != 0) {
                            x_1[4] = other_20;
                        }
                        float own_21 = h1[4];
                        float other_21 = rhi[12];
                        if (a != 0) {
                            other_21 = rlo[12];
                        }
                        x_1[5] = own_21;
                        if (a != 1) {
                            x_1[5] = other_21;
                        }
                        float own_22 = h1[6];
                        float other_22 = rhi[14];
                        if (a != 0) {
                            other_22 = rlo[14];
                        }
                        x_1[6] = own_22;
                        if (a != 0) {
                            x_1[6] = other_22;
                        }
                        float own_23 = h1[6];
                        float other_23 = rhi[14];
                        if (a != 0) {
                            other_23 = rlo[14];
                        }
                        x_1[7] = own_23;
                        if (a != 1) {
                            x_1[7] = other_23;
                        }
                        float own_24 = h0[5];
                        float other_24 = rhi[9];
                        if (a != 0) {
                            other_24 = rlo[9];
                        }
                        x_1[8] = own_24;
                        if (a != 0) {
                            x_1[8] = other_24;
                        }
                        float own_25 = h0[5];
                        float other_25 = rhi[9];
                        if (a != 0) {
                            other_25 = rlo[9];
                        }
                        x_1[9] = own_25;
                        if (a != 1) {
                            x_1[9] = other_25;
                        }
                        float own_26 = h0[7];
                        float other_26 = rhi[11];
                        if (a != 0) {
                            other_26 = rlo[11];
                        }
                        x_1[10] = own_26;
                        if (a != 0) {
                            x_1[10] = other_26;
                        }
                        float own_27 = h0[7];
                        float other_27 = rhi[11];
                        if (a != 0) {
                            other_27 = rlo[11];
                        }
                        x_1[11] = own_27;
                        if (a != 1) {
                            x_1[11] = other_27;
                        }
                        float own_28 = h1[5];
                        float other_28 = rhi[13];
                        if (a != 0) {
                            other_28 = rlo[13];
                        }
                        x_1[12] = own_28;
                        if (a != 0) {
                            x_1[12] = other_28;
                        }
                        float own_29 = h1[5];
                        float other_29 = rhi[13];
                        if (a != 0) {
                            other_29 = rlo[13];
                        }
                        x_1[13] = own_29;
                        if (a != 1) {
                            x_1[13] = other_29;
                        }
                        float own_30 = h1[7];
                        float other_30 = rhi[15];
                        if (a != 0) {
                            other_30 = rlo[15];
                        }
                        x_1[14] = own_30;
                        if (a != 0) {
                            x_1[14] = other_30;
                        }
                        float own_31 = h1[7];
                        float other_31 = rhi[15];
                        if (a != 0) {
                            other_31 = rlo[15];
                        }
                        x_1[15] = own_31;
                        if (a != 1) {
                            x_1[15] = other_31;
                        }
                        float2 sc2_1 = make_float2(scores[1], scores[1]);
                        float2 _f32x2_mul_a_182 = make_float2(x_1[0], x_1[1]);
                        float2 xs_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_182), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[0] = xs_8.x;
                        x_1[1] = xs_8.y;
                        float2 _f32x2_mul_a_183 = make_float2(x_1[2], x_1[3]);
                        float2 xs_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_183), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[2] = xs_9.x;
                        x_1[3] = xs_9.y;
                        float2 _f32x2_mul_a_184 = make_float2(x_1[4], x_1[5]);
                        float2 xs_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_184), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[4] = xs_10.x;
                        x_1[5] = xs_10.y;
                        float2 _f32x2_mul_a_185 = make_float2(x_1[6], x_1[7]);
                        float2 xs_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_185), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[6] = xs_11.x;
                        x_1[7] = xs_11.y;
                        float2 _f32x2_mul_a_186 = make_float2(x_1[8], x_1[9]);
                        float2 xs_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_186), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[8] = xs_12.x;
                        x_1[9] = xs_12.y;
                        float2 _f32x2_mul_a_187 = make_float2(x_1[10], x_1[11]);
                        float2 xs_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_187), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[10] = xs_13.x;
                        x_1[11] = xs_13.y;
                        float2 _f32x2_mul_a_188 = make_float2(x_1[12], x_1[13]);
                        float2 xs_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_188), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[12] = xs_14.x;
                        x_1[13] = xs_14.y;
                        float2 _f32x2_mul_a_189 = make_float2(x_1[14], x_1[15]);
                        float2 xs_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xs_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_189), "l"(*(const unsigned long long*)&sc2_1));
                        x_1[14] = xs_15.x;
                        x_1[15] = xs_15.y;
                        float amax_1 = x_1[0];
                        float _max_190;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_190) : "f"(amax_1), "f"(x_1[1]));
                        amax_1 = _max_190;
                        float _max_191;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_191) : "f"(amax_1), "f"(x_1[2]));
                        amax_1 = _max_191;
                        float _max_192;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_192) : "f"(amax_1), "f"(x_1[3]));
                        amax_1 = _max_192;
                        float _max_193;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_193) : "f"(amax_1), "f"(x_1[4]));
                        amax_1 = _max_193;
                        float _max_194;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_194) : "f"(amax_1), "f"(x_1[5]));
                        amax_1 = _max_194;
                        float _max_195;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_195) : "f"(amax_1), "f"(x_1[6]));
                        amax_1 = _max_195;
                        float _max_196;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_196) : "f"(amax_1), "f"(x_1[7]));
                        amax_1 = _max_196;
                        float _max_197;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_197) : "f"(amax_1), "f"(x_1[8]));
                        amax_1 = _max_197;
                        float _max_198;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_198) : "f"(amax_1), "f"(x_1[9]));
                        amax_1 = _max_198;
                        float _max_199;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_199) : "f"(amax_1), "f"(x_1[10]));
                        amax_1 = _max_199;
                        float _max_200;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_200) : "f"(amax_1), "f"(x_1[11]));
                        amax_1 = _max_200;
                        float _max_201;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_201) : "f"(amax_1), "f"(x_1[12]));
                        amax_1 = _max_201;
                        float _max_202;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_202) : "f"(amax_1), "f"(x_1[13]));
                        amax_1 = _max_202;
                        float _max_203;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_203) : "f"(amax_1), "f"(x_1[14]));
                        amax_1 = _max_203;
                        float _max_204;
                        asm("max.xorsign.abs.f32 %0, %1, %2;" : "=f"(_max_204) : "f"(amax_1), "f"(x_1[15]));
                        amax_1 = _max_204;
                        float amax_mag_1 = __uint_as_float(__as_u32(amax_1) & 2147483647);
                        float sfc_1;
                        asm("mul.rn.f32 %0, %1, %2;" : "=f"(sfc_1) : "f"(norm), "f"(mul_f32_rn_noftz(amax_mag_1, 0.16666667f)));
                        uint16_t sf_pair_1;
                        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(sf_pair_1) : "f"(0.0f), "f"(sfc_1));
                        unsigned int sf_byte_1 = (unsigned int)sf_pair_1 & 255;
                        uint32_t sf_f16_1;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sf_f16_1) : "h"((uint16_t)((uint16_t)sf_byte_1)));
                        float sf_rt_1;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(sf_rt_1) : "h"((uint16_t)(sf_f16_1)));
                        float _rcp_205 = approx_rcp(sf_rt_1);
                        float enc_1;
                        asm("min.f32 %0, %1, %2;" : "=f"(enc_1) : "f"(mul_f32_rn_noftz(norm, _rcp_205)), "f"(3.4028235e+38f));
                        float mask_1;
                        asm("min.f32 %0, %1, %2;" : "=f"(mask_1) : "f"(mul_f32_rn_noftz(sf_rt_1, 1e+30f)), "f"(1.0f));
                        float enc_m_1;
                        asm("mul.rn.f32 %0, %1, %2;" : "=f"(enc_m_1) : "f"(enc_1), "f"(mask_1));
                        float2 em2_1 = make_float2(enc_m_1, enc_m_1);
                        float2 _f32x2_mul_a_206 = make_float2(x_1[0], x_1[1]);
                        float2 xe_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_206), "l"(*(const unsigned long long*)&em2_1));
                        x_1[0] = xe_8.x;
                        x_1[1] = xe_8.y;
                        float2 _f32x2_mul_a_207 = make_float2(x_1[2], x_1[3]);
                        float2 xe_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_207), "l"(*(const unsigned long long*)&em2_1));
                        x_1[2] = xe_9.x;
                        x_1[3] = xe_9.y;
                        float2 _f32x2_mul_a_208 = make_float2(x_1[4], x_1[5]);
                        float2 xe_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_208), "l"(*(const unsigned long long*)&em2_1));
                        x_1[4] = xe_10.x;
                        x_1[5] = xe_10.y;
                        float2 _f32x2_mul_a_209 = make_float2(x_1[6], x_1[7]);
                        float2 xe_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_209), "l"(*(const unsigned long long*)&em2_1));
                        x_1[6] = xe_11.x;
                        x_1[7] = xe_11.y;
                        float2 _f32x2_mul_a_210 = make_float2(x_1[8], x_1[9]);
                        float2 xe_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_210), "l"(*(const unsigned long long*)&em2_1));
                        x_1[8] = xe_12.x;
                        x_1[9] = xe_12.y;
                        float2 _f32x2_mul_a_211 = make_float2(x_1[10], x_1[11]);
                        float2 xe_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_211), "l"(*(const unsigned long long*)&em2_1));
                        x_1[10] = xe_13.x;
                        x_1[11] = xe_13.y;
                        float2 _f32x2_mul_a_212 = make_float2(x_1[12], x_1[13]);
                        float2 xe_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_212), "l"(*(const unsigned long long*)&em2_1));
                        x_1[12] = xe_14.x;
                        x_1[13] = xe_14.y;
                        float2 _f32x2_mul_a_213 = make_float2(x_1[14], x_1[15]);
                        float2 xe_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xe_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_213), "l"(*(const unsigned long long*)&em2_1));
                        x_1[14] = xe_15.x;
                        x_1[15] = xe_15.y;
                        alignas(8) unsigned int packed_1[2];
                        asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(packed_1[0]) : "f"(x_1[0]), "f"(x_1[1]), "f"(x_1[2]), "f"(x_1[3]), "f"(x_1[4]), "f"(x_1[5]), "f"(x_1[6]), "f"(x_1[7]));
                        asm volatile(" { .reg .b8 __b0, __b1, __b2, __b3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b0, %2, %1; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b1, %4, %3; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b2, %6, %5; \n"             " cvt.rn.satfinite.e2m1x2.f32 __b3, %8, %7; \n"             " mov.b32 %0, {__b0, __b1, __b2, __b3}; \n"             " } \n"             : "=r"(packed_1[1]) : "f"(x_1[8]), "f"(x_1[9]), "f"(x_1[10]), "f"(x_1[11]), "f"(x_1[12]), "f"(x_1[13]), "f"(x_1[14]), "f"(x_1[15]));
                        asm volatile("st.shared.v2.b32 [%0], {%1,%2};" :: "r"(sm_fc1_addr + sst * 2048 + (unsigned int)(tok_1 * 32 + warp * 8)), "r"(packed_1[0]), "r"(packed_1[1]) : "memory");
                        int sf_row_1 = fb + block * 256 + s0 + tok_1;
                        int sf_offset_1 = ((sf_row_1 >> 7) * 48 + (sf_col >> 2)) * 512 + (sf_row_1 & 31) * 16 + (sf_row_1 >> 5 & 3) * 4 + (sf_col & 3);
                        fc1_out_sf[sf_offset_1] = (uint8_t)sf_byte_1;
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(sfull_addr + (sst) * 8);
                        sst += 1;
                        if (sst == 4) { sst = 0; _phase_sempty ^= 1; }
                        if (s0 == 256) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile(
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                :: "r"((tf_addr) & 0xFEFFFFFF) : "memory");
                        }
                        if (s0 == 0) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile(
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                                :: "r"((lo_addr + (lcur) * 8) & 0xFEFFFFFF) : "memory");
                            lcur += 1;
                            if (lcur == 2) { lcur = 0; }
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((ce_addr + (cst) * 8) & 0xFEFFFFFF) : "memory");
                    cst += 1;
                    if (cst == 2) { cst = 0; _phase_cf ^= 1; }
                }
                if (ph == 1) {
                    float alpha_1 = fc2_alpha[e];
                    int t = warp * 32 + lane;
                    int lane_2 = lane;
                    int odd = lane_2 & 1;
                    int word = t - odd >> 1;
                    int h0_1 = m_pair * 256 + cta * 128;
                    alignas(8) unsigned int dlo[5];
                    alignas(8) unsigned int dhi[5];
                    long long lrec[5] = {0};
                    mbarrier_wait(cf_addr + (cst) * 8, _phase_cf);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int tql_0 = warp * 16 + (lane_2 & 15);
                    if (tql_0 < valid && (lane_2 >> 4 ^ 0) == 0) {
                        lrec[0] = token_src_metadata[(db + block * 256 + tql_0 >> 4 << 5) + (epi_copy << 4) + (db + block * 256 + tql_0 & 15)];
                    }
                    int tql_1 = 64 + warp * 16 + (lane_2 & 15);
                    if (tql_1 < valid && (lane_2 >> 4 ^ 1) == 0) {
                        lrec[1] = token_src_metadata[(db + block * 256 + tql_1 >> 4 << 5) + (epi_copy << 4) + (db + block * 256 + tql_1 & 15)];
                    }
                    int tql_2 = 128 + warp * 16 + (lane_2 & 15);
                    if (tql_2 < valid && (lane_2 >> 4 ^ 0) == 0) {
                        lrec[2] = token_src_metadata[(db + block * 256 + tql_2 >> 4 << 5) + (epi_copy << 4) + (db + block * 256 + tql_2 & 15)];
                    }
                    int tql_3 = 192 + warp * 16 + (lane_2 & 15);
                    if (tql_3 < valid && (lane_2 >> 4 ^ 1) == 0) {
                        lrec[3] = token_src_metadata[(db + block * 256 + tql_3 >> 4 << 5) + (epi_copy << 4) + (db + block * 256 + tql_3 & 15)];
                    }
                    int tql_4 = 256 + warp * 16 + (lane_2 & 15);
                    if (tql_4 < valid && (lane_2 >> 4 ^ 0) == 0) {
                        lrec[4] = token_src_metadata[(db + block * 256 + tql_4 >> 4 << 5) + (epi_copy << 4) + (db + block * 256 + tql_4 & 15)];
                    }
                    unsigned int acc_col_1 = cst * 256;
                    unsigned int t_col = (cst ^ 1) * 256;
                    if (256 < valid) {
                        unsigned int scol_0 = t_col;
                        unsigned int buf_0 = sm_f2_addr + (unsigned int)(4 + nit * 4 & 0) * 18432;
                        alignas(8) float vals_0[64];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[1])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[3])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[5])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[7])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[9])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[10])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[11])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[13])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[14])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[15])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[16])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[17])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[18])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[19])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[20])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[21])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[22])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[23])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[24])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[25])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[26])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[27])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[28])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[29])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[30])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[31]))
                            : "r"(taddr + (unsigned int)(warp * 32 << 16) + scol_0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_0[32])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[33])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[34])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[35])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[36])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[37])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[38])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[39])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[40])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[41])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[42])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[43])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[44])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[45])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[46])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[47])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[48])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[49])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[50])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[51])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[52])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[53])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[54])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[55])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[56])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[57])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[58])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[59])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[60])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[61])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[62])), "=r"(*reinterpret_cast<uint32_t*>(&vals_0[63]))
                            : "r"(taddr + (unsigned int)(warp * 32 + 16 << 16) + scol_0));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((tf_addr) & 0xFEFFFFFF) : "memory");
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float2 alpha2_0 = make_float2(alpha_1, alpha_1);
                        float2 _f32x2_mul_a_214 = make_float2(vals_0[0], vals_0[1]);
                        float2 va2_0;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_0) : "l"(*(const unsigned long long*)&_f32x2_mul_a_214), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[0] = va2_0.x;
                        vals_0[1] = va2_0.y;
                        float2 _f32x2_mul_a_215 = make_float2(vals_0[2], vals_0[3]);
                        float2 va2_1;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_1) : "l"(*(const unsigned long long*)&_f32x2_mul_a_215), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[2] = va2_1.x;
                        vals_0[3] = va2_1.y;
                        float2 _f32x2_mul_a_216 = make_float2(vals_0[4], vals_0[5]);
                        float2 va2_2;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_216), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[4] = va2_2.x;
                        vals_0[5] = va2_2.y;
                        float2 _f32x2_mul_a_217 = make_float2(vals_0[6], vals_0[7]);
                        float2 va2_3;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_3) : "l"(*(const unsigned long long*)&_f32x2_mul_a_217), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[6] = va2_3.x;
                        vals_0[7] = va2_3.y;
                        float2 _f32x2_mul_a_218 = make_float2(vals_0[8], vals_0[9]);
                        float2 va2_4;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_4) : "l"(*(const unsigned long long*)&_f32x2_mul_a_218), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[8] = va2_4.x;
                        vals_0[9] = va2_4.y;
                        float2 _f32x2_mul_a_219 = make_float2(vals_0[10], vals_0[11]);
                        float2 va2_5;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_5) : "l"(*(const unsigned long long*)&_f32x2_mul_a_219), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[10] = va2_5.x;
                        vals_0[11] = va2_5.y;
                        float2 _f32x2_mul_a_220 = make_float2(vals_0[12], vals_0[13]);
                        float2 va2_6;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_6) : "l"(*(const unsigned long long*)&_f32x2_mul_a_220), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[12] = va2_6.x;
                        vals_0[13] = va2_6.y;
                        float2 _f32x2_mul_a_221 = make_float2(vals_0[14], vals_0[15]);
                        float2 va2_7;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_7) : "l"(*(const unsigned long long*)&_f32x2_mul_a_221), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[14] = va2_7.x;
                        vals_0[15] = va2_7.y;
                        float2 _f32x2_mul_a_222 = make_float2(vals_0[16], vals_0[17]);
                        float2 va2_8;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_8) : "l"(*(const unsigned long long*)&_f32x2_mul_a_222), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[16] = va2_8.x;
                        vals_0[17] = va2_8.y;
                        float2 _f32x2_mul_a_223 = make_float2(vals_0[18], vals_0[19]);
                        float2 va2_9;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_9) : "l"(*(const unsigned long long*)&_f32x2_mul_a_223), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[18] = va2_9.x;
                        vals_0[19] = va2_9.y;
                        float2 _f32x2_mul_a_224 = make_float2(vals_0[20], vals_0[21]);
                        float2 va2_10;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_10) : "l"(*(const unsigned long long*)&_f32x2_mul_a_224), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[20] = va2_10.x;
                        vals_0[21] = va2_10.y;
                        float2 _f32x2_mul_a_225 = make_float2(vals_0[22], vals_0[23]);
                        float2 va2_11;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_11) : "l"(*(const unsigned long long*)&_f32x2_mul_a_225), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[22] = va2_11.x;
                        vals_0[23] = va2_11.y;
                        float2 _f32x2_mul_a_226 = make_float2(vals_0[24], vals_0[25]);
                        float2 va2_12;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_12) : "l"(*(const unsigned long long*)&_f32x2_mul_a_226), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[24] = va2_12.x;
                        vals_0[25] = va2_12.y;
                        float2 _f32x2_mul_a_227 = make_float2(vals_0[26], vals_0[27]);
                        float2 va2_13;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_13) : "l"(*(const unsigned long long*)&_f32x2_mul_a_227), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[26] = va2_13.x;
                        vals_0[27] = va2_13.y;
                        float2 _f32x2_mul_a_228 = make_float2(vals_0[28], vals_0[29]);
                        float2 va2_14;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_14) : "l"(*(const unsigned long long*)&_f32x2_mul_a_228), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[28] = va2_14.x;
                        vals_0[29] = va2_14.y;
                        float2 _f32x2_mul_a_229 = make_float2(vals_0[30], vals_0[31]);
                        float2 va2_15;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_15) : "l"(*(const unsigned long long*)&_f32x2_mul_a_229), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[30] = va2_15.x;
                        vals_0[31] = va2_15.y;
                        float2 _f32x2_mul_a_230 = make_float2(vals_0[32], vals_0[33]);
                        float2 va2_16;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_16) : "l"(*(const unsigned long long*)&_f32x2_mul_a_230), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[32] = va2_16.x;
                        vals_0[33] = va2_16.y;
                        float2 _f32x2_mul_a_231 = make_float2(vals_0[34], vals_0[35]);
                        float2 va2_17;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_17) : "l"(*(const unsigned long long*)&_f32x2_mul_a_231), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[34] = va2_17.x;
                        vals_0[35] = va2_17.y;
                        float2 _f32x2_mul_a_232 = make_float2(vals_0[36], vals_0[37]);
                        float2 va2_18;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_18) : "l"(*(const unsigned long long*)&_f32x2_mul_a_232), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[36] = va2_18.x;
                        vals_0[37] = va2_18.y;
                        float2 _f32x2_mul_a_233 = make_float2(vals_0[38], vals_0[39]);
                        float2 va2_19;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_19) : "l"(*(const unsigned long long*)&_f32x2_mul_a_233), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[38] = va2_19.x;
                        vals_0[39] = va2_19.y;
                        float2 _f32x2_mul_a_234 = make_float2(vals_0[40], vals_0[41]);
                        float2 va2_20;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_20) : "l"(*(const unsigned long long*)&_f32x2_mul_a_234), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[40] = va2_20.x;
                        vals_0[41] = va2_20.y;
                        float2 _f32x2_mul_a_235 = make_float2(vals_0[42], vals_0[43]);
                        float2 va2_21;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_21) : "l"(*(const unsigned long long*)&_f32x2_mul_a_235), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[42] = va2_21.x;
                        vals_0[43] = va2_21.y;
                        float2 _f32x2_mul_a_236 = make_float2(vals_0[44], vals_0[45]);
                        float2 va2_22;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_22) : "l"(*(const unsigned long long*)&_f32x2_mul_a_236), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[44] = va2_22.x;
                        vals_0[45] = va2_22.y;
                        float2 _f32x2_mul_a_237 = make_float2(vals_0[46], vals_0[47]);
                        float2 va2_23;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_23) : "l"(*(const unsigned long long*)&_f32x2_mul_a_237), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[46] = va2_23.x;
                        vals_0[47] = va2_23.y;
                        float2 _f32x2_mul_a_238 = make_float2(vals_0[48], vals_0[49]);
                        float2 va2_24;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_24) : "l"(*(const unsigned long long*)&_f32x2_mul_a_238), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[48] = va2_24.x;
                        vals_0[49] = va2_24.y;
                        float2 _f32x2_mul_a_239 = make_float2(vals_0[50], vals_0[51]);
                        float2 va2_25;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_25) : "l"(*(const unsigned long long*)&_f32x2_mul_a_239), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[50] = va2_25.x;
                        vals_0[51] = va2_25.y;
                        float2 _f32x2_mul_a_240 = make_float2(vals_0[52], vals_0[53]);
                        float2 va2_26;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_26) : "l"(*(const unsigned long long*)&_f32x2_mul_a_240), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[52] = va2_26.x;
                        vals_0[53] = va2_26.y;
                        float2 _f32x2_mul_a_241 = make_float2(vals_0[54], vals_0[55]);
                        float2 va2_27;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_27) : "l"(*(const unsigned long long*)&_f32x2_mul_a_241), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[54] = va2_27.x;
                        vals_0[55] = va2_27.y;
                        float2 _f32x2_mul_a_242 = make_float2(vals_0[56], vals_0[57]);
                        float2 va2_28;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_28) : "l"(*(const unsigned long long*)&_f32x2_mul_a_242), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[56] = va2_28.x;
                        vals_0[57] = va2_28.y;
                        float2 _f32x2_mul_a_243 = make_float2(vals_0[58], vals_0[59]);
                        float2 va2_29;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_29) : "l"(*(const unsigned long long*)&_f32x2_mul_a_243), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[58] = va2_29.x;
                        vals_0[59] = va2_29.y;
                        float2 _f32x2_mul_a_244 = make_float2(vals_0[60], vals_0[61]);
                        float2 va2_30;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_30) : "l"(*(const unsigned long long*)&_f32x2_mul_a_244), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[60] = va2_30.x;
                        vals_0[61] = va2_30.y;
                        float2 _f32x2_mul_a_245 = make_float2(vals_0[62], vals_0[63]);
                        float2 va2_31;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_31) : "l"(*(const unsigned long long*)&_f32x2_mul_a_245), "l"(*(const unsigned long long*)&alpha2_0));
                        vals_0[62] = va2_31.x;
                        vals_0[63] = va2_31.y;
                        alignas(8) unsigned int pa_0[2];
                        alignas(8) unsigned int pb_0[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 0], vals_0[_lp*2+1 + 0]));
                            pa_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 32], vals_0[_lp*2+1 + 32]));
                            pb_0[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_246 = static_cast<uint32_t>(buf_0 + (unsigned int)((lane_2 & 7) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_246), "r"(*reinterpret_cast<const uint32_t*>(&pa_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_0[1]))
                            : "memory");
                        alignas(8) unsigned int pa_1[2];
                        alignas(8) unsigned int pb_1[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 4], vals_0[_lp*2+1 + 4]));
                            pa_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 36], vals_0[_lp*2+1 + 36]));
                            pb_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_247 = static_cast<uint32_t>(buf_0 + (unsigned int)((8 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_247), "r"(*reinterpret_cast<const uint32_t*>(&pa_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_1[1]))
                            : "memory");
                        alignas(8) unsigned int pa_2[2];
                        alignas(8) unsigned int pb_2[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 8], vals_0[_lp*2+1 + 8]));
                            pa_2[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 40], vals_0[_lp*2+1 + 40]));
                            pb_2[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_248 = static_cast<uint32_t>(buf_0 + (unsigned int)((16 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_248), "r"(*reinterpret_cast<const uint32_t*>(&pa_2[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_2[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_2[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_2[1]))
                            : "memory");
                        alignas(8) unsigned int pa_3[2];
                        alignas(8) unsigned int pb_3[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 12], vals_0[_lp*2+1 + 12]));
                            pa_3[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 44], vals_0[_lp*2+1 + 44]));
                            pb_3[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_249 = static_cast<uint32_t>(buf_0 + (unsigned int)((24 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_249), "r"(*reinterpret_cast<const uint32_t*>(&pa_3[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_3[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_3[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_3[1]))
                            : "memory");
                        alignas(8) unsigned int pa_4[2];
                        alignas(8) unsigned int pb_4[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 16], vals_0[_lp*2+1 + 16]));
                            pa_4[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 48], vals_0[_lp*2+1 + 48]));
                            pb_4[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_250 = static_cast<uint32_t>(buf_0 + (unsigned int)((32 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_250), "r"(*reinterpret_cast<const uint32_t*>(&pa_4[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_4[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_4[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_4[1]))
                            : "memory");
                        alignas(8) unsigned int pa_5[2];
                        alignas(8) unsigned int pb_5[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 20], vals_0[_lp*2+1 + 20]));
                            pa_5[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 52], vals_0[_lp*2+1 + 52]));
                            pb_5[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_251 = static_cast<uint32_t>(buf_0 + (unsigned int)((40 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_251), "r"(*reinterpret_cast<const uint32_t*>(&pa_5[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_5[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_5[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_5[1]))
                            : "memory");
                        alignas(8) unsigned int pa_6[2];
                        alignas(8) unsigned int pb_6[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 24], vals_0[_lp*2+1 + 24]));
                            pa_6[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 56], vals_0[_lp*2+1 + 56]));
                            pb_6[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_252 = static_cast<uint32_t>(buf_0 + (unsigned int)((48 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_252), "r"(*reinterpret_cast<const uint32_t*>(&pa_6[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_6[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_6[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_6[1]))
                            : "memory");
                        alignas(8) unsigned int pa_7[2];
                        alignas(8) unsigned int pb_7[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 28], vals_0[_lp*2+1 + 28]));
                            pa_7[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_0[_lp*2 + 60], vals_0[_lp*2+1 + 60]));
                            pb_7[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_253 = static_cast<uint32_t>(buf_0 + (unsigned int)((56 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_253), "r"(*reinterpret_cast<const uint32_t*>(&pa_7[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_7[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_7[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_7[1]))
                            : "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        unsigned long long d64_0 = 0ull;
                        int tqd_0 = 256 + warp * 16 + (lane_2 & 15);
                        if (tqd_0 < valid && (lane_2 >> 4 ^ 0) == 0) {
                            int llo_0 = (int)(lrec[4] & 4294967295ll);
                            int lrank_0 = cake_floor_mod<int>(llo_0 >> 24 & 255, mega_pg_world);
                            unsigned long long lbase_0 = peer_base[0];
                            if (lrank_0 == 1) {
                                lbase_0 = peer_base[1];
                            }
                            if (lrank_0 == 2) {
                                lbase_0 = peer_base[2];
                            }
                            if (lrank_0 == 3) {
                                lbase_0 = peer_base[3];
                            }
                            if (lrank_0 == 4) {
                                lbase_0 = peer_base[4];
                            }
                            if (lrank_0 == 5) {
                                lbase_0 = peer_base[5];
                            }
                            if (lrank_0 == 6) {
                                lbase_0 = peer_base[6];
                            }
                            if (lrank_0 == 7) {
                                lbase_0 = peer_base[7];
                            }
                            d64_0 = lbase_0 + (unsigned long long)(((llo_0 & 65535) * 6 + (llo_0 >> 16 & 255)) * 7168 + h0_1) * 2ull;
                        }
                        if (d64_0 != 0ull) {
                            int row_0 = warp * 16 + (lane_2 & 15);
                            unsigned int src_0 = buf_0 + (unsigned int)(row_0 * 272);
                            {
                                void* _cpbulk_dst_254 = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(d64_0));
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_254), "r"(src_0), "r"((uint32_t)(256))
                                    : "memory");
                            }
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    } else {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    if (0 < valid) {
                        unsigned int buf_1 = sm_f2_addr + (unsigned int)(nit * 4 & 0) * 18432;
                        alignas(8) float vals_1[64];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[1])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[3])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[5])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[7])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[9])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[10])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[11])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[13])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[14])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[15])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[16])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[17])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[18])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[19])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[20])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[21])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[22])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[23])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[24])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[25])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[26])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[27])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[28])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[29])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[30])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[31]))
                            : "r"(taddr + (unsigned int)(warp * 32 << 16) + acc_col_1 + 0));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_1[32])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[33])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[34])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[35])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[36])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[37])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[38])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[39])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[40])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[41])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[42])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[43])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[44])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[45])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[46])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[47])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[48])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[49])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[50])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[51])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[52])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[53])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[54])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[55])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[56])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[57])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[58])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[59])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[60])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[61])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[62])), "=r"(*reinterpret_cast<uint32_t*>(&vals_1[63]))
                            : "r"(taddr + (unsigned int)(warp * 32 + 16 << 16) + acc_col_1 + 0));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((lo_addr + (lcur) * 8) & 0xFEFFFFFF) : "memory");
                        lcur += 1;
                        if (lcur == 2) { lcur = 0; }
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float2 alpha2_1 = make_float2(alpha_1, alpha_1);
                        float2 _f32x2_mul_a_255 = make_float2(vals_1[0], vals_1[1]);
                        float2 va2_32;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_32) : "l"(*(const unsigned long long*)&_f32x2_mul_a_255), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[0] = va2_32.x;
                        vals_1[1] = va2_32.y;
                        float2 _f32x2_mul_a_256 = make_float2(vals_1[2], vals_1[3]);
                        float2 va2_33;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_33) : "l"(*(const unsigned long long*)&_f32x2_mul_a_256), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[2] = va2_33.x;
                        vals_1[3] = va2_33.y;
                        float2 _f32x2_mul_a_257 = make_float2(vals_1[4], vals_1[5]);
                        float2 va2_34;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_34) : "l"(*(const unsigned long long*)&_f32x2_mul_a_257), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[4] = va2_34.x;
                        vals_1[5] = va2_34.y;
                        float2 _f32x2_mul_a_258 = make_float2(vals_1[6], vals_1[7]);
                        float2 va2_35;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_35) : "l"(*(const unsigned long long*)&_f32x2_mul_a_258), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[6] = va2_35.x;
                        vals_1[7] = va2_35.y;
                        float2 _f32x2_mul_a_259 = make_float2(vals_1[8], vals_1[9]);
                        float2 va2_36;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_36) : "l"(*(const unsigned long long*)&_f32x2_mul_a_259), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[8] = va2_36.x;
                        vals_1[9] = va2_36.y;
                        float2 _f32x2_mul_a_260 = make_float2(vals_1[10], vals_1[11]);
                        float2 va2_37;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_37) : "l"(*(const unsigned long long*)&_f32x2_mul_a_260), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[10] = va2_37.x;
                        vals_1[11] = va2_37.y;
                        float2 _f32x2_mul_a_261 = make_float2(vals_1[12], vals_1[13]);
                        float2 va2_38;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_38) : "l"(*(const unsigned long long*)&_f32x2_mul_a_261), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[12] = va2_38.x;
                        vals_1[13] = va2_38.y;
                        float2 _f32x2_mul_a_262 = make_float2(vals_1[14], vals_1[15]);
                        float2 va2_39;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_39) : "l"(*(const unsigned long long*)&_f32x2_mul_a_262), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[14] = va2_39.x;
                        vals_1[15] = va2_39.y;
                        float2 _f32x2_mul_a_263 = make_float2(vals_1[16], vals_1[17]);
                        float2 va2_40;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_40) : "l"(*(const unsigned long long*)&_f32x2_mul_a_263), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[16] = va2_40.x;
                        vals_1[17] = va2_40.y;
                        float2 _f32x2_mul_a_264 = make_float2(vals_1[18], vals_1[19]);
                        float2 va2_41;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_41) : "l"(*(const unsigned long long*)&_f32x2_mul_a_264), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[18] = va2_41.x;
                        vals_1[19] = va2_41.y;
                        float2 _f32x2_mul_a_265 = make_float2(vals_1[20], vals_1[21]);
                        float2 va2_42;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_42) : "l"(*(const unsigned long long*)&_f32x2_mul_a_265), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[20] = va2_42.x;
                        vals_1[21] = va2_42.y;
                        float2 _f32x2_mul_a_266 = make_float2(vals_1[22], vals_1[23]);
                        float2 va2_43;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_43) : "l"(*(const unsigned long long*)&_f32x2_mul_a_266), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[22] = va2_43.x;
                        vals_1[23] = va2_43.y;
                        float2 _f32x2_mul_a_267 = make_float2(vals_1[24], vals_1[25]);
                        float2 va2_44;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_44) : "l"(*(const unsigned long long*)&_f32x2_mul_a_267), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[24] = va2_44.x;
                        vals_1[25] = va2_44.y;
                        float2 _f32x2_mul_a_268 = make_float2(vals_1[26], vals_1[27]);
                        float2 va2_45;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_45) : "l"(*(const unsigned long long*)&_f32x2_mul_a_268), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[26] = va2_45.x;
                        vals_1[27] = va2_45.y;
                        float2 _f32x2_mul_a_269 = make_float2(vals_1[28], vals_1[29]);
                        float2 va2_46;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_46) : "l"(*(const unsigned long long*)&_f32x2_mul_a_269), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[28] = va2_46.x;
                        vals_1[29] = va2_46.y;
                        float2 _f32x2_mul_a_270 = make_float2(vals_1[30], vals_1[31]);
                        float2 va2_47;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_47) : "l"(*(const unsigned long long*)&_f32x2_mul_a_270), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[30] = va2_47.x;
                        vals_1[31] = va2_47.y;
                        float2 _f32x2_mul_a_271 = make_float2(vals_1[32], vals_1[33]);
                        float2 va2_48;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_48) : "l"(*(const unsigned long long*)&_f32x2_mul_a_271), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[32] = va2_48.x;
                        vals_1[33] = va2_48.y;
                        float2 _f32x2_mul_a_272 = make_float2(vals_1[34], vals_1[35]);
                        float2 va2_49;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_49) : "l"(*(const unsigned long long*)&_f32x2_mul_a_272), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[34] = va2_49.x;
                        vals_1[35] = va2_49.y;
                        float2 _f32x2_mul_a_273 = make_float2(vals_1[36], vals_1[37]);
                        float2 va2_50;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_50) : "l"(*(const unsigned long long*)&_f32x2_mul_a_273), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[36] = va2_50.x;
                        vals_1[37] = va2_50.y;
                        float2 _f32x2_mul_a_274 = make_float2(vals_1[38], vals_1[39]);
                        float2 va2_51;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_51) : "l"(*(const unsigned long long*)&_f32x2_mul_a_274), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[38] = va2_51.x;
                        vals_1[39] = va2_51.y;
                        float2 _f32x2_mul_a_275 = make_float2(vals_1[40], vals_1[41]);
                        float2 va2_52;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_52) : "l"(*(const unsigned long long*)&_f32x2_mul_a_275), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[40] = va2_52.x;
                        vals_1[41] = va2_52.y;
                        float2 _f32x2_mul_a_276 = make_float2(vals_1[42], vals_1[43]);
                        float2 va2_53;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_53) : "l"(*(const unsigned long long*)&_f32x2_mul_a_276), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[42] = va2_53.x;
                        vals_1[43] = va2_53.y;
                        float2 _f32x2_mul_a_277 = make_float2(vals_1[44], vals_1[45]);
                        float2 va2_54;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_54) : "l"(*(const unsigned long long*)&_f32x2_mul_a_277), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[44] = va2_54.x;
                        vals_1[45] = va2_54.y;
                        float2 _f32x2_mul_a_278 = make_float2(vals_1[46], vals_1[47]);
                        float2 va2_55;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_55) : "l"(*(const unsigned long long*)&_f32x2_mul_a_278), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[46] = va2_55.x;
                        vals_1[47] = va2_55.y;
                        float2 _f32x2_mul_a_279 = make_float2(vals_1[48], vals_1[49]);
                        float2 va2_56;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_56) : "l"(*(const unsigned long long*)&_f32x2_mul_a_279), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[48] = va2_56.x;
                        vals_1[49] = va2_56.y;
                        float2 _f32x2_mul_a_280 = make_float2(vals_1[50], vals_1[51]);
                        float2 va2_57;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_57) : "l"(*(const unsigned long long*)&_f32x2_mul_a_280), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[50] = va2_57.x;
                        vals_1[51] = va2_57.y;
                        float2 _f32x2_mul_a_281 = make_float2(vals_1[52], vals_1[53]);
                        float2 va2_58;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_58) : "l"(*(const unsigned long long*)&_f32x2_mul_a_281), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[52] = va2_58.x;
                        vals_1[53] = va2_58.y;
                        float2 _f32x2_mul_a_282 = make_float2(vals_1[54], vals_1[55]);
                        float2 va2_59;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_59) : "l"(*(const unsigned long long*)&_f32x2_mul_a_282), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[54] = va2_59.x;
                        vals_1[55] = va2_59.y;
                        float2 _f32x2_mul_a_283 = make_float2(vals_1[56], vals_1[57]);
                        float2 va2_60;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_60) : "l"(*(const unsigned long long*)&_f32x2_mul_a_283), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[56] = va2_60.x;
                        vals_1[57] = va2_60.y;
                        float2 _f32x2_mul_a_284 = make_float2(vals_1[58], vals_1[59]);
                        float2 va2_61;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_61) : "l"(*(const unsigned long long*)&_f32x2_mul_a_284), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[58] = va2_61.x;
                        vals_1[59] = va2_61.y;
                        float2 _f32x2_mul_a_285 = make_float2(vals_1[60], vals_1[61]);
                        float2 va2_62;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_62) : "l"(*(const unsigned long long*)&_f32x2_mul_a_285), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[60] = va2_62.x;
                        vals_1[61] = va2_62.y;
                        float2 _f32x2_mul_a_286 = make_float2(vals_1[62], vals_1[63]);
                        float2 va2_63;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_63) : "l"(*(const unsigned long long*)&_f32x2_mul_a_286), "l"(*(const unsigned long long*)&alpha2_1));
                        vals_1[62] = va2_63.x;
                        vals_1[63] = va2_63.y;
                        alignas(8) unsigned int pa_8[2];
                        alignas(8) unsigned int pb_8[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 0], vals_1[_lp*2+1 + 0]));
                            pa_8[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 32], vals_1[_lp*2+1 + 32]));
                            pb_8[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_287 = static_cast<uint32_t>(buf_1 + (unsigned int)((lane_2 & 7) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_287), "r"(*reinterpret_cast<const uint32_t*>(&pa_8[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_8[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_8[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_8[1]))
                            : "memory");
                        alignas(8) unsigned int pa_9[2];
                        alignas(8) unsigned int pb_9[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 4], vals_1[_lp*2+1 + 4]));
                            pa_9[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 36], vals_1[_lp*2+1 + 36]));
                            pb_9[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_288 = static_cast<uint32_t>(buf_1 + (unsigned int)((8 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_288), "r"(*reinterpret_cast<const uint32_t*>(&pa_9[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_9[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_9[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_9[1]))
                            : "memory");
                        alignas(8) unsigned int pa_10[2];
                        alignas(8) unsigned int pb_10[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 8], vals_1[_lp*2+1 + 8]));
                            pa_10[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 40], vals_1[_lp*2+1 + 40]));
                            pb_10[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_289 = static_cast<uint32_t>(buf_1 + (unsigned int)((16 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_289), "r"(*reinterpret_cast<const uint32_t*>(&pa_10[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_10[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_10[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_10[1]))
                            : "memory");
                        alignas(8) unsigned int pa_11[2];
                        alignas(8) unsigned int pb_11[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 12], vals_1[_lp*2+1 + 12]));
                            pa_11[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 44], vals_1[_lp*2+1 + 44]));
                            pb_11[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_290 = static_cast<uint32_t>(buf_1 + (unsigned int)((24 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_290), "r"(*reinterpret_cast<const uint32_t*>(&pa_11[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_11[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_11[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_11[1]))
                            : "memory");
                        alignas(8) unsigned int pa_12[2];
                        alignas(8) unsigned int pb_12[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 16], vals_1[_lp*2+1 + 16]));
                            pa_12[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 48], vals_1[_lp*2+1 + 48]));
                            pb_12[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_291 = static_cast<uint32_t>(buf_1 + (unsigned int)((32 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_291), "r"(*reinterpret_cast<const uint32_t*>(&pa_12[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_12[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_12[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_12[1]))
                            : "memory");
                        alignas(8) unsigned int pa_13[2];
                        alignas(8) unsigned int pb_13[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 20], vals_1[_lp*2+1 + 20]));
                            pa_13[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 52], vals_1[_lp*2+1 + 52]));
                            pb_13[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_292 = static_cast<uint32_t>(buf_1 + (unsigned int)((40 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_292), "r"(*reinterpret_cast<const uint32_t*>(&pa_13[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_13[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_13[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_13[1]))
                            : "memory");
                        alignas(8) unsigned int pa_14[2];
                        alignas(8) unsigned int pb_14[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 24], vals_1[_lp*2+1 + 24]));
                            pa_14[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 56], vals_1[_lp*2+1 + 56]));
                            pb_14[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_293 = static_cast<uint32_t>(buf_1 + (unsigned int)((48 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_293), "r"(*reinterpret_cast<const uint32_t*>(&pa_14[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_14[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_14[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_14[1]))
                            : "memory");
                        alignas(8) unsigned int pa_15[2];
                        alignas(8) unsigned int pb_15[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 28], vals_1[_lp*2+1 + 28]));
                            pa_15[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_1[_lp*2 + 60], vals_1[_lp*2+1 + 60]));
                            pb_15[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_294 = static_cast<uint32_t>(buf_1 + (unsigned int)((56 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_294), "r"(*reinterpret_cast<const uint32_t*>(&pa_15[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_15[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_15[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_15[1]))
                            : "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        unsigned long long d64_1 = 0ull;
                        int tqd_1 = warp * 16 + (lane_2 & 15);
                        if (tqd_1 < valid && (lane_2 >> 4 ^ 0) == 0) {
                            int llo_1 = (int)(lrec[0] & 4294967295ll);
                            int lrank_1 = cake_floor_mod<int>(llo_1 >> 24 & 255, mega_pg_world);
                            unsigned long long lbase_1 = peer_base[0];
                            if (lrank_1 == 1) {
                                lbase_1 = peer_base[1];
                            }
                            if (lrank_1 == 2) {
                                lbase_1 = peer_base[2];
                            }
                            if (lrank_1 == 3) {
                                lbase_1 = peer_base[3];
                            }
                            if (lrank_1 == 4) {
                                lbase_1 = peer_base[4];
                            }
                            if (lrank_1 == 5) {
                                lbase_1 = peer_base[5];
                            }
                            if (lrank_1 == 6) {
                                lbase_1 = peer_base[6];
                            }
                            if (lrank_1 == 7) {
                                lbase_1 = peer_base[7];
                            }
                            d64_1 = lbase_1 + (unsigned long long)(((llo_1 & 65535) * 6 + (llo_1 >> 16 & 255)) * 7168 + h0_1) * 2ull;
                        }
                        if (d64_1 != 0ull) {
                            int row_1 = warp * 16 + (lane_2 & 15);
                            unsigned int src_1 = buf_1 + (unsigned int)(row_1 * 272);
                            {
                                void* _cpbulk_dst_295 = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(d64_1));
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_295), "r"(src_1), "r"((uint32_t)(256))
                                    : "memory");
                            }
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    } else {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    if (64 < valid) {
                        unsigned int buf_2 = sm_f2_addr + (unsigned int)(1 + nit * 4 & 0) * 18432;
                        alignas(8) float vals_2[64];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[1])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[3])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[5])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[7])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[9])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[10])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[11])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[13])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[14])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[15])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[16])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[17])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[18])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[19])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[20])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[21])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[22])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[23])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[24])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[25])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[26])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[27])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[28])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[29])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[30])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[31]))
                            : "r"(taddr + (unsigned int)(warp * 32 << 16) + acc_col_1 + 64));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_2[32])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[33])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[34])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[35])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[36])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[37])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[38])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[39])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[40])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[41])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[42])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[43])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[44])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[45])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[46])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[47])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[48])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[49])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[50])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[51])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[52])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[53])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[54])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[55])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[56])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[57])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[58])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[59])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[60])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[61])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[62])), "=r"(*reinterpret_cast<uint32_t*>(&vals_2[63]))
                            : "r"(taddr + (unsigned int)(warp * 32 + 16 << 16) + acc_col_1 + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float2 alpha2_2 = make_float2(alpha_1, alpha_1);
                        float2 _f32x2_mul_a_296 = make_float2(vals_2[0], vals_2[1]);
                        float2 va2_64;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_64) : "l"(*(const unsigned long long*)&_f32x2_mul_a_296), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[0] = va2_64.x;
                        vals_2[1] = va2_64.y;
                        float2 _f32x2_mul_a_297 = make_float2(vals_2[2], vals_2[3]);
                        float2 va2_65;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_65) : "l"(*(const unsigned long long*)&_f32x2_mul_a_297), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[2] = va2_65.x;
                        vals_2[3] = va2_65.y;
                        float2 _f32x2_mul_a_298 = make_float2(vals_2[4], vals_2[5]);
                        float2 va2_66;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_66) : "l"(*(const unsigned long long*)&_f32x2_mul_a_298), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[4] = va2_66.x;
                        vals_2[5] = va2_66.y;
                        float2 _f32x2_mul_a_299 = make_float2(vals_2[6], vals_2[7]);
                        float2 va2_67;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_67) : "l"(*(const unsigned long long*)&_f32x2_mul_a_299), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[6] = va2_67.x;
                        vals_2[7] = va2_67.y;
                        float2 _f32x2_mul_a_300 = make_float2(vals_2[8], vals_2[9]);
                        float2 va2_68;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_68) : "l"(*(const unsigned long long*)&_f32x2_mul_a_300), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[8] = va2_68.x;
                        vals_2[9] = va2_68.y;
                        float2 _f32x2_mul_a_301 = make_float2(vals_2[10], vals_2[11]);
                        float2 va2_69;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_69) : "l"(*(const unsigned long long*)&_f32x2_mul_a_301), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[10] = va2_69.x;
                        vals_2[11] = va2_69.y;
                        float2 _f32x2_mul_a_302 = make_float2(vals_2[12], vals_2[13]);
                        float2 va2_70;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_70) : "l"(*(const unsigned long long*)&_f32x2_mul_a_302), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[12] = va2_70.x;
                        vals_2[13] = va2_70.y;
                        float2 _f32x2_mul_a_303 = make_float2(vals_2[14], vals_2[15]);
                        float2 va2_71;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_71) : "l"(*(const unsigned long long*)&_f32x2_mul_a_303), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[14] = va2_71.x;
                        vals_2[15] = va2_71.y;
                        float2 _f32x2_mul_a_304 = make_float2(vals_2[16], vals_2[17]);
                        float2 va2_72;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_72) : "l"(*(const unsigned long long*)&_f32x2_mul_a_304), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[16] = va2_72.x;
                        vals_2[17] = va2_72.y;
                        float2 _f32x2_mul_a_305 = make_float2(vals_2[18], vals_2[19]);
                        float2 va2_73;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_73) : "l"(*(const unsigned long long*)&_f32x2_mul_a_305), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[18] = va2_73.x;
                        vals_2[19] = va2_73.y;
                        float2 _f32x2_mul_a_306 = make_float2(vals_2[20], vals_2[21]);
                        float2 va2_74;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_74) : "l"(*(const unsigned long long*)&_f32x2_mul_a_306), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[20] = va2_74.x;
                        vals_2[21] = va2_74.y;
                        float2 _f32x2_mul_a_307 = make_float2(vals_2[22], vals_2[23]);
                        float2 va2_75;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_75) : "l"(*(const unsigned long long*)&_f32x2_mul_a_307), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[22] = va2_75.x;
                        vals_2[23] = va2_75.y;
                        float2 _f32x2_mul_a_308 = make_float2(vals_2[24], vals_2[25]);
                        float2 va2_76;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_76) : "l"(*(const unsigned long long*)&_f32x2_mul_a_308), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[24] = va2_76.x;
                        vals_2[25] = va2_76.y;
                        float2 _f32x2_mul_a_309 = make_float2(vals_2[26], vals_2[27]);
                        float2 va2_77;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_77) : "l"(*(const unsigned long long*)&_f32x2_mul_a_309), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[26] = va2_77.x;
                        vals_2[27] = va2_77.y;
                        float2 _f32x2_mul_a_310 = make_float2(vals_2[28], vals_2[29]);
                        float2 va2_78;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_78) : "l"(*(const unsigned long long*)&_f32x2_mul_a_310), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[28] = va2_78.x;
                        vals_2[29] = va2_78.y;
                        float2 _f32x2_mul_a_311 = make_float2(vals_2[30], vals_2[31]);
                        float2 va2_79;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_79) : "l"(*(const unsigned long long*)&_f32x2_mul_a_311), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[30] = va2_79.x;
                        vals_2[31] = va2_79.y;
                        float2 _f32x2_mul_a_312 = make_float2(vals_2[32], vals_2[33]);
                        float2 va2_80;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_80) : "l"(*(const unsigned long long*)&_f32x2_mul_a_312), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[32] = va2_80.x;
                        vals_2[33] = va2_80.y;
                        float2 _f32x2_mul_a_313 = make_float2(vals_2[34], vals_2[35]);
                        float2 va2_81;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_81) : "l"(*(const unsigned long long*)&_f32x2_mul_a_313), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[34] = va2_81.x;
                        vals_2[35] = va2_81.y;
                        float2 _f32x2_mul_a_314 = make_float2(vals_2[36], vals_2[37]);
                        float2 va2_82;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_82) : "l"(*(const unsigned long long*)&_f32x2_mul_a_314), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[36] = va2_82.x;
                        vals_2[37] = va2_82.y;
                        float2 _f32x2_mul_a_315 = make_float2(vals_2[38], vals_2[39]);
                        float2 va2_83;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_83) : "l"(*(const unsigned long long*)&_f32x2_mul_a_315), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[38] = va2_83.x;
                        vals_2[39] = va2_83.y;
                        float2 _f32x2_mul_a_316 = make_float2(vals_2[40], vals_2[41]);
                        float2 va2_84;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_84) : "l"(*(const unsigned long long*)&_f32x2_mul_a_316), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[40] = va2_84.x;
                        vals_2[41] = va2_84.y;
                        float2 _f32x2_mul_a_317 = make_float2(vals_2[42], vals_2[43]);
                        float2 va2_85;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_85) : "l"(*(const unsigned long long*)&_f32x2_mul_a_317), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[42] = va2_85.x;
                        vals_2[43] = va2_85.y;
                        float2 _f32x2_mul_a_318 = make_float2(vals_2[44], vals_2[45]);
                        float2 va2_86;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_86) : "l"(*(const unsigned long long*)&_f32x2_mul_a_318), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[44] = va2_86.x;
                        vals_2[45] = va2_86.y;
                        float2 _f32x2_mul_a_319 = make_float2(vals_2[46], vals_2[47]);
                        float2 va2_87;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_87) : "l"(*(const unsigned long long*)&_f32x2_mul_a_319), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[46] = va2_87.x;
                        vals_2[47] = va2_87.y;
                        float2 _f32x2_mul_a_320 = make_float2(vals_2[48], vals_2[49]);
                        float2 va2_88;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_88) : "l"(*(const unsigned long long*)&_f32x2_mul_a_320), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[48] = va2_88.x;
                        vals_2[49] = va2_88.y;
                        float2 _f32x2_mul_a_321 = make_float2(vals_2[50], vals_2[51]);
                        float2 va2_89;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_89) : "l"(*(const unsigned long long*)&_f32x2_mul_a_321), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[50] = va2_89.x;
                        vals_2[51] = va2_89.y;
                        float2 _f32x2_mul_a_322 = make_float2(vals_2[52], vals_2[53]);
                        float2 va2_90;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_90) : "l"(*(const unsigned long long*)&_f32x2_mul_a_322), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[52] = va2_90.x;
                        vals_2[53] = va2_90.y;
                        float2 _f32x2_mul_a_323 = make_float2(vals_2[54], vals_2[55]);
                        float2 va2_91;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_91) : "l"(*(const unsigned long long*)&_f32x2_mul_a_323), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[54] = va2_91.x;
                        vals_2[55] = va2_91.y;
                        float2 _f32x2_mul_a_324 = make_float2(vals_2[56], vals_2[57]);
                        float2 va2_92;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_92) : "l"(*(const unsigned long long*)&_f32x2_mul_a_324), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[56] = va2_92.x;
                        vals_2[57] = va2_92.y;
                        float2 _f32x2_mul_a_325 = make_float2(vals_2[58], vals_2[59]);
                        float2 va2_93;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_93) : "l"(*(const unsigned long long*)&_f32x2_mul_a_325), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[58] = va2_93.x;
                        vals_2[59] = va2_93.y;
                        float2 _f32x2_mul_a_326 = make_float2(vals_2[60], vals_2[61]);
                        float2 va2_94;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_94) : "l"(*(const unsigned long long*)&_f32x2_mul_a_326), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[60] = va2_94.x;
                        vals_2[61] = va2_94.y;
                        float2 _f32x2_mul_a_327 = make_float2(vals_2[62], vals_2[63]);
                        float2 va2_95;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_95) : "l"(*(const unsigned long long*)&_f32x2_mul_a_327), "l"(*(const unsigned long long*)&alpha2_2));
                        vals_2[62] = va2_95.x;
                        vals_2[63] = va2_95.y;
                        alignas(8) unsigned int pa_16[2];
                        alignas(8) unsigned int pb_16[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 0], vals_2[_lp*2+1 + 0]));
                            pa_16[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 32], vals_2[_lp*2+1 + 32]));
                            pb_16[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_328 = static_cast<uint32_t>(buf_2 + (unsigned int)((lane_2 & 7) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_328), "r"(*reinterpret_cast<const uint32_t*>(&pa_16[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_16[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_16[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_16[1]))
                            : "memory");
                        alignas(8) unsigned int pa_17[2];
                        alignas(8) unsigned int pb_17[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 4], vals_2[_lp*2+1 + 4]));
                            pa_17[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 36], vals_2[_lp*2+1 + 36]));
                            pb_17[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_329 = static_cast<uint32_t>(buf_2 + (unsigned int)((8 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_329), "r"(*reinterpret_cast<const uint32_t*>(&pa_17[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_17[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_17[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_17[1]))
                            : "memory");
                        alignas(8) unsigned int pa_18[2];
                        alignas(8) unsigned int pb_18[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 8], vals_2[_lp*2+1 + 8]));
                            pa_18[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 40], vals_2[_lp*2+1 + 40]));
                            pb_18[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_330 = static_cast<uint32_t>(buf_2 + (unsigned int)((16 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_330), "r"(*reinterpret_cast<const uint32_t*>(&pa_18[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_18[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_18[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_18[1]))
                            : "memory");
                        alignas(8) unsigned int pa_19[2];
                        alignas(8) unsigned int pb_19[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 12], vals_2[_lp*2+1 + 12]));
                            pa_19[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 44], vals_2[_lp*2+1 + 44]));
                            pb_19[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_331 = static_cast<uint32_t>(buf_2 + (unsigned int)((24 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_331), "r"(*reinterpret_cast<const uint32_t*>(&pa_19[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_19[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_19[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_19[1]))
                            : "memory");
                        alignas(8) unsigned int pa_20[2];
                        alignas(8) unsigned int pb_20[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 16], vals_2[_lp*2+1 + 16]));
                            pa_20[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 48], vals_2[_lp*2+1 + 48]));
                            pb_20[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_332 = static_cast<uint32_t>(buf_2 + (unsigned int)((32 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_332), "r"(*reinterpret_cast<const uint32_t*>(&pa_20[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_20[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_20[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_20[1]))
                            : "memory");
                        alignas(8) unsigned int pa_21[2];
                        alignas(8) unsigned int pb_21[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 20], vals_2[_lp*2+1 + 20]));
                            pa_21[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 52], vals_2[_lp*2+1 + 52]));
                            pb_21[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_333 = static_cast<uint32_t>(buf_2 + (unsigned int)((40 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_333), "r"(*reinterpret_cast<const uint32_t*>(&pa_21[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_21[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_21[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_21[1]))
                            : "memory");
                        alignas(8) unsigned int pa_22[2];
                        alignas(8) unsigned int pb_22[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 24], vals_2[_lp*2+1 + 24]));
                            pa_22[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 56], vals_2[_lp*2+1 + 56]));
                            pb_22[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_334 = static_cast<uint32_t>(buf_2 + (unsigned int)((48 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_334), "r"(*reinterpret_cast<const uint32_t*>(&pa_22[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_22[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_22[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_22[1]))
                            : "memory");
                        alignas(8) unsigned int pa_23[2];
                        alignas(8) unsigned int pb_23[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 28], vals_2[_lp*2+1 + 28]));
                            pa_23[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_2[_lp*2 + 60], vals_2[_lp*2+1 + 60]));
                            pb_23[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_335 = static_cast<uint32_t>(buf_2 + (unsigned int)((56 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_335), "r"(*reinterpret_cast<const uint32_t*>(&pa_23[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_23[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_23[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_23[1]))
                            : "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        unsigned long long d64_2 = 0ull;
                        int tqd_2 = 64 + warp * 16 + (lane_2 & 15);
                        if (tqd_2 < valid && (lane_2 >> 4 ^ 1) == 0) {
                            int llo_2 = (int)(lrec[1] & 4294967295ll);
                            int lrank_2 = cake_floor_mod<int>(llo_2 >> 24 & 255, mega_pg_world);
                            unsigned long long lbase_2 = peer_base[0];
                            if (lrank_2 == 1) {
                                lbase_2 = peer_base[1];
                            }
                            if (lrank_2 == 2) {
                                lbase_2 = peer_base[2];
                            }
                            if (lrank_2 == 3) {
                                lbase_2 = peer_base[3];
                            }
                            if (lrank_2 == 4) {
                                lbase_2 = peer_base[4];
                            }
                            if (lrank_2 == 5) {
                                lbase_2 = peer_base[5];
                            }
                            if (lrank_2 == 6) {
                                lbase_2 = peer_base[6];
                            }
                            if (lrank_2 == 7) {
                                lbase_2 = peer_base[7];
                            }
                            d64_2 = lbase_2 + (unsigned long long)(((llo_2 & 65535) * 6 + (llo_2 >> 16 & 255)) * 7168 + h0_1) * 2ull;
                        }
                        if (d64_2 != 0ull) {
                            int row_2 = warp * 16 + (lane_2 & 15);
                            unsigned int src_2 = buf_2 + (unsigned int)(row_2 * 272);
                            {
                                void* _cpbulk_dst_336 = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(d64_2));
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_336), "r"(src_2), "r"((uint32_t)(256))
                                    : "memory");
                            }
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    } else {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    if (128 < valid) {
                        unsigned int buf_3 = sm_f2_addr + (unsigned int)(2 + nit * 4 & 0) * 18432;
                        alignas(8) float vals_3[64];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[1])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[3])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[5])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[7])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[9])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[10])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[11])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[13])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[14])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[15])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[16])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[17])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[18])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[19])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[20])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[21])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[22])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[23])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[24])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[25])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[26])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[27])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[28])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[29])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[30])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[31]))
                            : "r"(taddr + (unsigned int)(warp * 32 << 16) + acc_col_1 + 128));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_3[32])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[33])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[34])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[35])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[36])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[37])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[38])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[39])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[40])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[41])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[42])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[43])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[44])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[45])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[46])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[47])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[48])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[49])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[50])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[51])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[52])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[53])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[54])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[55])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[56])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[57])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[58])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[59])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[60])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[61])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[62])), "=r"(*reinterpret_cast<uint32_t*>(&vals_3[63]))
                            : "r"(taddr + (unsigned int)(warp * 32 + 16 << 16) + acc_col_1 + 128));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float2 alpha2_3 = make_float2(alpha_1, alpha_1);
                        float2 _f32x2_mul_a_337 = make_float2(vals_3[0], vals_3[1]);
                        float2 va2_96;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_96) : "l"(*(const unsigned long long*)&_f32x2_mul_a_337), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[0] = va2_96.x;
                        vals_3[1] = va2_96.y;
                        float2 _f32x2_mul_a_338 = make_float2(vals_3[2], vals_3[3]);
                        float2 va2_97;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_97) : "l"(*(const unsigned long long*)&_f32x2_mul_a_338), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[2] = va2_97.x;
                        vals_3[3] = va2_97.y;
                        float2 _f32x2_mul_a_339 = make_float2(vals_3[4], vals_3[5]);
                        float2 va2_98;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_98) : "l"(*(const unsigned long long*)&_f32x2_mul_a_339), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[4] = va2_98.x;
                        vals_3[5] = va2_98.y;
                        float2 _f32x2_mul_a_340 = make_float2(vals_3[6], vals_3[7]);
                        float2 va2_99;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_99) : "l"(*(const unsigned long long*)&_f32x2_mul_a_340), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[6] = va2_99.x;
                        vals_3[7] = va2_99.y;
                        float2 _f32x2_mul_a_341 = make_float2(vals_3[8], vals_3[9]);
                        float2 va2_100;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_100) : "l"(*(const unsigned long long*)&_f32x2_mul_a_341), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[8] = va2_100.x;
                        vals_3[9] = va2_100.y;
                        float2 _f32x2_mul_a_342 = make_float2(vals_3[10], vals_3[11]);
                        float2 va2_101;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_101) : "l"(*(const unsigned long long*)&_f32x2_mul_a_342), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[10] = va2_101.x;
                        vals_3[11] = va2_101.y;
                        float2 _f32x2_mul_a_343 = make_float2(vals_3[12], vals_3[13]);
                        float2 va2_102;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_102) : "l"(*(const unsigned long long*)&_f32x2_mul_a_343), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[12] = va2_102.x;
                        vals_3[13] = va2_102.y;
                        float2 _f32x2_mul_a_344 = make_float2(vals_3[14], vals_3[15]);
                        float2 va2_103;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_103) : "l"(*(const unsigned long long*)&_f32x2_mul_a_344), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[14] = va2_103.x;
                        vals_3[15] = va2_103.y;
                        float2 _f32x2_mul_a_345 = make_float2(vals_3[16], vals_3[17]);
                        float2 va2_104;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_104) : "l"(*(const unsigned long long*)&_f32x2_mul_a_345), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[16] = va2_104.x;
                        vals_3[17] = va2_104.y;
                        float2 _f32x2_mul_a_346 = make_float2(vals_3[18], vals_3[19]);
                        float2 va2_105;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_105) : "l"(*(const unsigned long long*)&_f32x2_mul_a_346), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[18] = va2_105.x;
                        vals_3[19] = va2_105.y;
                        float2 _f32x2_mul_a_347 = make_float2(vals_3[20], vals_3[21]);
                        float2 va2_106;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_106) : "l"(*(const unsigned long long*)&_f32x2_mul_a_347), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[20] = va2_106.x;
                        vals_3[21] = va2_106.y;
                        float2 _f32x2_mul_a_348 = make_float2(vals_3[22], vals_3[23]);
                        float2 va2_107;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_107) : "l"(*(const unsigned long long*)&_f32x2_mul_a_348), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[22] = va2_107.x;
                        vals_3[23] = va2_107.y;
                        float2 _f32x2_mul_a_349 = make_float2(vals_3[24], vals_3[25]);
                        float2 va2_108;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_108) : "l"(*(const unsigned long long*)&_f32x2_mul_a_349), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[24] = va2_108.x;
                        vals_3[25] = va2_108.y;
                        float2 _f32x2_mul_a_350 = make_float2(vals_3[26], vals_3[27]);
                        float2 va2_109;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_109) : "l"(*(const unsigned long long*)&_f32x2_mul_a_350), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[26] = va2_109.x;
                        vals_3[27] = va2_109.y;
                        float2 _f32x2_mul_a_351 = make_float2(vals_3[28], vals_3[29]);
                        float2 va2_110;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_110) : "l"(*(const unsigned long long*)&_f32x2_mul_a_351), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[28] = va2_110.x;
                        vals_3[29] = va2_110.y;
                        float2 _f32x2_mul_a_352 = make_float2(vals_3[30], vals_3[31]);
                        float2 va2_111;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_111) : "l"(*(const unsigned long long*)&_f32x2_mul_a_352), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[30] = va2_111.x;
                        vals_3[31] = va2_111.y;
                        float2 _f32x2_mul_a_353 = make_float2(vals_3[32], vals_3[33]);
                        float2 va2_112;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_112) : "l"(*(const unsigned long long*)&_f32x2_mul_a_353), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[32] = va2_112.x;
                        vals_3[33] = va2_112.y;
                        float2 _f32x2_mul_a_354 = make_float2(vals_3[34], vals_3[35]);
                        float2 va2_113;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_113) : "l"(*(const unsigned long long*)&_f32x2_mul_a_354), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[34] = va2_113.x;
                        vals_3[35] = va2_113.y;
                        float2 _f32x2_mul_a_355 = make_float2(vals_3[36], vals_3[37]);
                        float2 va2_114;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_114) : "l"(*(const unsigned long long*)&_f32x2_mul_a_355), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[36] = va2_114.x;
                        vals_3[37] = va2_114.y;
                        float2 _f32x2_mul_a_356 = make_float2(vals_3[38], vals_3[39]);
                        float2 va2_115;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_115) : "l"(*(const unsigned long long*)&_f32x2_mul_a_356), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[38] = va2_115.x;
                        vals_3[39] = va2_115.y;
                        float2 _f32x2_mul_a_357 = make_float2(vals_3[40], vals_3[41]);
                        float2 va2_116;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_116) : "l"(*(const unsigned long long*)&_f32x2_mul_a_357), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[40] = va2_116.x;
                        vals_3[41] = va2_116.y;
                        float2 _f32x2_mul_a_358 = make_float2(vals_3[42], vals_3[43]);
                        float2 va2_117;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_117) : "l"(*(const unsigned long long*)&_f32x2_mul_a_358), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[42] = va2_117.x;
                        vals_3[43] = va2_117.y;
                        float2 _f32x2_mul_a_359 = make_float2(vals_3[44], vals_3[45]);
                        float2 va2_118;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_118) : "l"(*(const unsigned long long*)&_f32x2_mul_a_359), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[44] = va2_118.x;
                        vals_3[45] = va2_118.y;
                        float2 _f32x2_mul_a_360 = make_float2(vals_3[46], vals_3[47]);
                        float2 va2_119;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_119) : "l"(*(const unsigned long long*)&_f32x2_mul_a_360), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[46] = va2_119.x;
                        vals_3[47] = va2_119.y;
                        float2 _f32x2_mul_a_361 = make_float2(vals_3[48], vals_3[49]);
                        float2 va2_120;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_120) : "l"(*(const unsigned long long*)&_f32x2_mul_a_361), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[48] = va2_120.x;
                        vals_3[49] = va2_120.y;
                        float2 _f32x2_mul_a_362 = make_float2(vals_3[50], vals_3[51]);
                        float2 va2_121;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_121) : "l"(*(const unsigned long long*)&_f32x2_mul_a_362), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[50] = va2_121.x;
                        vals_3[51] = va2_121.y;
                        float2 _f32x2_mul_a_363 = make_float2(vals_3[52], vals_3[53]);
                        float2 va2_122;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_122) : "l"(*(const unsigned long long*)&_f32x2_mul_a_363), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[52] = va2_122.x;
                        vals_3[53] = va2_122.y;
                        float2 _f32x2_mul_a_364 = make_float2(vals_3[54], vals_3[55]);
                        float2 va2_123;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_123) : "l"(*(const unsigned long long*)&_f32x2_mul_a_364), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[54] = va2_123.x;
                        vals_3[55] = va2_123.y;
                        float2 _f32x2_mul_a_365 = make_float2(vals_3[56], vals_3[57]);
                        float2 va2_124;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_124) : "l"(*(const unsigned long long*)&_f32x2_mul_a_365), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[56] = va2_124.x;
                        vals_3[57] = va2_124.y;
                        float2 _f32x2_mul_a_366 = make_float2(vals_3[58], vals_3[59]);
                        float2 va2_125;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_125) : "l"(*(const unsigned long long*)&_f32x2_mul_a_366), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[58] = va2_125.x;
                        vals_3[59] = va2_125.y;
                        float2 _f32x2_mul_a_367 = make_float2(vals_3[60], vals_3[61]);
                        float2 va2_126;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_126) : "l"(*(const unsigned long long*)&_f32x2_mul_a_367), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[60] = va2_126.x;
                        vals_3[61] = va2_126.y;
                        float2 _f32x2_mul_a_368 = make_float2(vals_3[62], vals_3[63]);
                        float2 va2_127;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_127) : "l"(*(const unsigned long long*)&_f32x2_mul_a_368), "l"(*(const unsigned long long*)&alpha2_3));
                        vals_3[62] = va2_127.x;
                        vals_3[63] = va2_127.y;
                        alignas(8) unsigned int pa_24[2];
                        alignas(8) unsigned int pb_24[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 0], vals_3[_lp*2+1 + 0]));
                            pa_24[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 32], vals_3[_lp*2+1 + 32]));
                            pb_24[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_369 = static_cast<uint32_t>(buf_3 + (unsigned int)((lane_2 & 7) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_369), "r"(*reinterpret_cast<const uint32_t*>(&pa_24[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_24[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_24[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_24[1]))
                            : "memory");
                        alignas(8) unsigned int pa_25[2];
                        alignas(8) unsigned int pb_25[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 4], vals_3[_lp*2+1 + 4]));
                            pa_25[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 36], vals_3[_lp*2+1 + 36]));
                            pb_25[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_370 = static_cast<uint32_t>(buf_3 + (unsigned int)((8 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_370), "r"(*reinterpret_cast<const uint32_t*>(&pa_25[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_25[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_25[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_25[1]))
                            : "memory");
                        alignas(8) unsigned int pa_26[2];
                        alignas(8) unsigned int pb_26[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 8], vals_3[_lp*2+1 + 8]));
                            pa_26[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 40], vals_3[_lp*2+1 + 40]));
                            pb_26[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_371 = static_cast<uint32_t>(buf_3 + (unsigned int)((16 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_371), "r"(*reinterpret_cast<const uint32_t*>(&pa_26[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_26[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_26[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_26[1]))
                            : "memory");
                        alignas(8) unsigned int pa_27[2];
                        alignas(8) unsigned int pb_27[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 12], vals_3[_lp*2+1 + 12]));
                            pa_27[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 44], vals_3[_lp*2+1 + 44]));
                            pb_27[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_372 = static_cast<uint32_t>(buf_3 + (unsigned int)((24 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_372), "r"(*reinterpret_cast<const uint32_t*>(&pa_27[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_27[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_27[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_27[1]))
                            : "memory");
                        alignas(8) unsigned int pa_28[2];
                        alignas(8) unsigned int pb_28[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 16], vals_3[_lp*2+1 + 16]));
                            pa_28[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 48], vals_3[_lp*2+1 + 48]));
                            pb_28[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_373 = static_cast<uint32_t>(buf_3 + (unsigned int)((32 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_373), "r"(*reinterpret_cast<const uint32_t*>(&pa_28[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_28[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_28[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_28[1]))
                            : "memory");
                        alignas(8) unsigned int pa_29[2];
                        alignas(8) unsigned int pb_29[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 20], vals_3[_lp*2+1 + 20]));
                            pa_29[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 52], vals_3[_lp*2+1 + 52]));
                            pb_29[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_374 = static_cast<uint32_t>(buf_3 + (unsigned int)((40 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_374), "r"(*reinterpret_cast<const uint32_t*>(&pa_29[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_29[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_29[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_29[1]))
                            : "memory");
                        alignas(8) unsigned int pa_30[2];
                        alignas(8) unsigned int pb_30[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 24], vals_3[_lp*2+1 + 24]));
                            pa_30[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 56], vals_3[_lp*2+1 + 56]));
                            pb_30[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_375 = static_cast<uint32_t>(buf_3 + (unsigned int)((48 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_375), "r"(*reinterpret_cast<const uint32_t*>(&pa_30[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_30[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_30[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_30[1]))
                            : "memory");
                        alignas(8) unsigned int pa_31[2];
                        alignas(8) unsigned int pb_31[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 28], vals_3[_lp*2+1 + 28]));
                            pa_31[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_3[_lp*2 + 60], vals_3[_lp*2+1 + 60]));
                            pb_31[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_376 = static_cast<uint32_t>(buf_3 + (unsigned int)((56 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_376), "r"(*reinterpret_cast<const uint32_t*>(&pa_31[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_31[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_31[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_31[1]))
                            : "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        unsigned long long d64_3 = 0ull;
                        int tqd_3 = 128 + warp * 16 + (lane_2 & 15);
                        if (tqd_3 < valid && (lane_2 >> 4 ^ 0) == 0) {
                            int llo_3 = (int)(lrec[2] & 4294967295ll);
                            int lrank_3 = cake_floor_mod<int>(llo_3 >> 24 & 255, mega_pg_world);
                            unsigned long long lbase_3 = peer_base[0];
                            if (lrank_3 == 1) {
                                lbase_3 = peer_base[1];
                            }
                            if (lrank_3 == 2) {
                                lbase_3 = peer_base[2];
                            }
                            if (lrank_3 == 3) {
                                lbase_3 = peer_base[3];
                            }
                            if (lrank_3 == 4) {
                                lbase_3 = peer_base[4];
                            }
                            if (lrank_3 == 5) {
                                lbase_3 = peer_base[5];
                            }
                            if (lrank_3 == 6) {
                                lbase_3 = peer_base[6];
                            }
                            if (lrank_3 == 7) {
                                lbase_3 = peer_base[7];
                            }
                            d64_3 = lbase_3 + (unsigned long long)(((llo_3 & 65535) * 6 + (llo_3 >> 16 & 255)) * 7168 + h0_1) * 2ull;
                        }
                        if (d64_3 != 0ull) {
                            int row_3 = warp * 16 + (lane_2 & 15);
                            unsigned int src_3 = buf_3 + (unsigned int)(row_3 * 272);
                            {
                                void* _cpbulk_dst_377 = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(d64_3));
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_377), "r"(src_3), "r"((uint32_t)(256))
                                    : "memory");
                            }
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    } else {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    if (192 < valid) {
                        unsigned int buf_4 = sm_f2_addr + (unsigned int)(3 + nit * 4 & 0) * 18432;
                        alignas(8) float vals_4[64];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[1])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[2])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[3])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[5])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[6])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[7])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[8])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[9])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[10])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[11])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[12])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[13])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[14])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[15])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[16])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[17])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[18])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[19])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[20])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[21])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[22])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[23])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[24])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[25])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[26])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[27])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[28])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[29])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[30])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[31]))
                            : "r"(taddr + (unsigned int)(warp * 32 << 16) + acc_col_1 + 192));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.16x256b.x8.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&vals_4[32])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[33])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[34])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[35])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[36])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[37])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[38])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[39])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[40])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[41])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[42])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[43])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[44])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[45])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[46])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[47])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[48])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[49])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[50])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[51])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[52])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[53])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[54])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[55])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[56])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[57])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[58])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[59])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[60])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[61])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[62])), "=r"(*reinterpret_cast<uint32_t*>(&vals_4[63]))
                            : "r"(taddr + (unsigned int)(warp * 32 + 16 << 16) + acc_col_1 + 192));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        float2 alpha2_4 = make_float2(alpha_1, alpha_1);
                        float2 _f32x2_mul_a_378 = make_float2(vals_4[0], vals_4[1]);
                        float2 va2_128;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_128) : "l"(*(const unsigned long long*)&_f32x2_mul_a_378), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[0] = va2_128.x;
                        vals_4[1] = va2_128.y;
                        float2 _f32x2_mul_a_379 = make_float2(vals_4[2], vals_4[3]);
                        float2 va2_129;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_129) : "l"(*(const unsigned long long*)&_f32x2_mul_a_379), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[2] = va2_129.x;
                        vals_4[3] = va2_129.y;
                        float2 _f32x2_mul_a_380 = make_float2(vals_4[4], vals_4[5]);
                        float2 va2_130;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_130) : "l"(*(const unsigned long long*)&_f32x2_mul_a_380), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[4] = va2_130.x;
                        vals_4[5] = va2_130.y;
                        float2 _f32x2_mul_a_381 = make_float2(vals_4[6], vals_4[7]);
                        float2 va2_131;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_131) : "l"(*(const unsigned long long*)&_f32x2_mul_a_381), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[6] = va2_131.x;
                        vals_4[7] = va2_131.y;
                        float2 _f32x2_mul_a_382 = make_float2(vals_4[8], vals_4[9]);
                        float2 va2_132;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_132) : "l"(*(const unsigned long long*)&_f32x2_mul_a_382), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[8] = va2_132.x;
                        vals_4[9] = va2_132.y;
                        float2 _f32x2_mul_a_383 = make_float2(vals_4[10], vals_4[11]);
                        float2 va2_133;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_133) : "l"(*(const unsigned long long*)&_f32x2_mul_a_383), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[10] = va2_133.x;
                        vals_4[11] = va2_133.y;
                        float2 _f32x2_mul_a_384 = make_float2(vals_4[12], vals_4[13]);
                        float2 va2_134;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_134) : "l"(*(const unsigned long long*)&_f32x2_mul_a_384), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[12] = va2_134.x;
                        vals_4[13] = va2_134.y;
                        float2 _f32x2_mul_a_385 = make_float2(vals_4[14], vals_4[15]);
                        float2 va2_135;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_135) : "l"(*(const unsigned long long*)&_f32x2_mul_a_385), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[14] = va2_135.x;
                        vals_4[15] = va2_135.y;
                        float2 _f32x2_mul_a_386 = make_float2(vals_4[16], vals_4[17]);
                        float2 va2_136;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_136) : "l"(*(const unsigned long long*)&_f32x2_mul_a_386), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[16] = va2_136.x;
                        vals_4[17] = va2_136.y;
                        float2 _f32x2_mul_a_387 = make_float2(vals_4[18], vals_4[19]);
                        float2 va2_137;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_137) : "l"(*(const unsigned long long*)&_f32x2_mul_a_387), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[18] = va2_137.x;
                        vals_4[19] = va2_137.y;
                        float2 _f32x2_mul_a_388 = make_float2(vals_4[20], vals_4[21]);
                        float2 va2_138;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_138) : "l"(*(const unsigned long long*)&_f32x2_mul_a_388), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[20] = va2_138.x;
                        vals_4[21] = va2_138.y;
                        float2 _f32x2_mul_a_389 = make_float2(vals_4[22], vals_4[23]);
                        float2 va2_139;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_139) : "l"(*(const unsigned long long*)&_f32x2_mul_a_389), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[22] = va2_139.x;
                        vals_4[23] = va2_139.y;
                        float2 _f32x2_mul_a_390 = make_float2(vals_4[24], vals_4[25]);
                        float2 va2_140;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_140) : "l"(*(const unsigned long long*)&_f32x2_mul_a_390), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[24] = va2_140.x;
                        vals_4[25] = va2_140.y;
                        float2 _f32x2_mul_a_391 = make_float2(vals_4[26], vals_4[27]);
                        float2 va2_141;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_141) : "l"(*(const unsigned long long*)&_f32x2_mul_a_391), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[26] = va2_141.x;
                        vals_4[27] = va2_141.y;
                        float2 _f32x2_mul_a_392 = make_float2(vals_4[28], vals_4[29]);
                        float2 va2_142;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_142) : "l"(*(const unsigned long long*)&_f32x2_mul_a_392), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[28] = va2_142.x;
                        vals_4[29] = va2_142.y;
                        float2 _f32x2_mul_a_393 = make_float2(vals_4[30], vals_4[31]);
                        float2 va2_143;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_143) : "l"(*(const unsigned long long*)&_f32x2_mul_a_393), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[30] = va2_143.x;
                        vals_4[31] = va2_143.y;
                        float2 _f32x2_mul_a_394 = make_float2(vals_4[32], vals_4[33]);
                        float2 va2_144;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_144) : "l"(*(const unsigned long long*)&_f32x2_mul_a_394), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[32] = va2_144.x;
                        vals_4[33] = va2_144.y;
                        float2 _f32x2_mul_a_395 = make_float2(vals_4[34], vals_4[35]);
                        float2 va2_145;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_145) : "l"(*(const unsigned long long*)&_f32x2_mul_a_395), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[34] = va2_145.x;
                        vals_4[35] = va2_145.y;
                        float2 _f32x2_mul_a_396 = make_float2(vals_4[36], vals_4[37]);
                        float2 va2_146;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_146) : "l"(*(const unsigned long long*)&_f32x2_mul_a_396), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[36] = va2_146.x;
                        vals_4[37] = va2_146.y;
                        float2 _f32x2_mul_a_397 = make_float2(vals_4[38], vals_4[39]);
                        float2 va2_147;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_147) : "l"(*(const unsigned long long*)&_f32x2_mul_a_397), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[38] = va2_147.x;
                        vals_4[39] = va2_147.y;
                        float2 _f32x2_mul_a_398 = make_float2(vals_4[40], vals_4[41]);
                        float2 va2_148;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_148) : "l"(*(const unsigned long long*)&_f32x2_mul_a_398), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[40] = va2_148.x;
                        vals_4[41] = va2_148.y;
                        float2 _f32x2_mul_a_399 = make_float2(vals_4[42], vals_4[43]);
                        float2 va2_149;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_149) : "l"(*(const unsigned long long*)&_f32x2_mul_a_399), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[42] = va2_149.x;
                        vals_4[43] = va2_149.y;
                        float2 _f32x2_mul_a_400 = make_float2(vals_4[44], vals_4[45]);
                        float2 va2_150;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_150) : "l"(*(const unsigned long long*)&_f32x2_mul_a_400), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[44] = va2_150.x;
                        vals_4[45] = va2_150.y;
                        float2 _f32x2_mul_a_401 = make_float2(vals_4[46], vals_4[47]);
                        float2 va2_151;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_151) : "l"(*(const unsigned long long*)&_f32x2_mul_a_401), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[46] = va2_151.x;
                        vals_4[47] = va2_151.y;
                        float2 _f32x2_mul_a_402 = make_float2(vals_4[48], vals_4[49]);
                        float2 va2_152;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_152) : "l"(*(const unsigned long long*)&_f32x2_mul_a_402), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[48] = va2_152.x;
                        vals_4[49] = va2_152.y;
                        float2 _f32x2_mul_a_403 = make_float2(vals_4[50], vals_4[51]);
                        float2 va2_153;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_153) : "l"(*(const unsigned long long*)&_f32x2_mul_a_403), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[50] = va2_153.x;
                        vals_4[51] = va2_153.y;
                        float2 _f32x2_mul_a_404 = make_float2(vals_4[52], vals_4[53]);
                        float2 va2_154;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_154) : "l"(*(const unsigned long long*)&_f32x2_mul_a_404), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[52] = va2_154.x;
                        vals_4[53] = va2_154.y;
                        float2 _f32x2_mul_a_405 = make_float2(vals_4[54], vals_4[55]);
                        float2 va2_155;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_155) : "l"(*(const unsigned long long*)&_f32x2_mul_a_405), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[54] = va2_155.x;
                        vals_4[55] = va2_155.y;
                        float2 _f32x2_mul_a_406 = make_float2(vals_4[56], vals_4[57]);
                        float2 va2_156;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_156) : "l"(*(const unsigned long long*)&_f32x2_mul_a_406), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[56] = va2_156.x;
                        vals_4[57] = va2_156.y;
                        float2 _f32x2_mul_a_407 = make_float2(vals_4[58], vals_4[59]);
                        float2 va2_157;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_157) : "l"(*(const unsigned long long*)&_f32x2_mul_a_407), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[58] = va2_157.x;
                        vals_4[59] = va2_157.y;
                        float2 _f32x2_mul_a_408 = make_float2(vals_4[60], vals_4[61]);
                        float2 va2_158;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_158) : "l"(*(const unsigned long long*)&_f32x2_mul_a_408), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[60] = va2_158.x;
                        vals_4[61] = va2_158.y;
                        float2 _f32x2_mul_a_409 = make_float2(vals_4[62], vals_4[63]);
                        float2 va2_159;
                        asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&va2_159) : "l"(*(const unsigned long long*)&_f32x2_mul_a_409), "l"(*(const unsigned long long*)&alpha2_4));
                        vals_4[62] = va2_159.x;
                        vals_4[63] = va2_159.y;
                        alignas(8) unsigned int pa_32[2];
                        alignas(8) unsigned int pb_32[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 0], vals_4[_lp*2+1 + 0]));
                            pa_32[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 32], vals_4[_lp*2+1 + 32]));
                            pb_32[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_410 = static_cast<uint32_t>(buf_4 + (unsigned int)((lane_2 & 7) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_410), "r"(*reinterpret_cast<const uint32_t*>(&pa_32[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_32[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_32[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_32[1]))
                            : "memory");
                        alignas(8) unsigned int pa_33[2];
                        alignas(8) unsigned int pb_33[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 4], vals_4[_lp*2+1 + 4]));
                            pa_33[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 36], vals_4[_lp*2+1 + 36]));
                            pb_33[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_411 = static_cast<uint32_t>(buf_4 + (unsigned int)((8 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_411), "r"(*reinterpret_cast<const uint32_t*>(&pa_33[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_33[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_33[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_33[1]))
                            : "memory");
                        alignas(8) unsigned int pa_34[2];
                        alignas(8) unsigned int pb_34[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 8], vals_4[_lp*2+1 + 8]));
                            pa_34[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 40], vals_4[_lp*2+1 + 40]));
                            pb_34[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_412 = static_cast<uint32_t>(buf_4 + (unsigned int)((16 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_412), "r"(*reinterpret_cast<const uint32_t*>(&pa_34[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_34[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_34[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_34[1]))
                            : "memory");
                        alignas(8) unsigned int pa_35[2];
                        alignas(8) unsigned int pb_35[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 12], vals_4[_lp*2+1 + 12]));
                            pa_35[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 44], vals_4[_lp*2+1 + 44]));
                            pb_35[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_413 = static_cast<uint32_t>(buf_4 + (unsigned int)((24 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_413), "r"(*reinterpret_cast<const uint32_t*>(&pa_35[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_35[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_35[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_35[1]))
                            : "memory");
                        alignas(8) unsigned int pa_36[2];
                        alignas(8) unsigned int pb_36[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 16], vals_4[_lp*2+1 + 16]));
                            pa_36[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 48], vals_4[_lp*2+1 + 48]));
                            pb_36[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_414 = static_cast<uint32_t>(buf_4 + (unsigned int)((32 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_414), "r"(*reinterpret_cast<const uint32_t*>(&pa_36[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_36[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_36[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_36[1]))
                            : "memory");
                        alignas(8) unsigned int pa_37[2];
                        alignas(8) unsigned int pb_37[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 20], vals_4[_lp*2+1 + 20]));
                            pa_37[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 52], vals_4[_lp*2+1 + 52]));
                            pb_37[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_415 = static_cast<uint32_t>(buf_4 + (unsigned int)((40 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_415), "r"(*reinterpret_cast<const uint32_t*>(&pa_37[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_37[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_37[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_37[1]))
                            : "memory");
                        alignas(8) unsigned int pa_38[2];
                        alignas(8) unsigned int pb_38[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 24], vals_4[_lp*2+1 + 24]));
                            pa_38[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 56], vals_4[_lp*2+1 + 56]));
                            pb_38[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_416 = static_cast<uint32_t>(buf_4 + (unsigned int)((48 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_416), "r"(*reinterpret_cast<const uint32_t*>(&pa_38[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_38[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_38[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_38[1]))
                            : "memory");
                        alignas(8) unsigned int pa_39[2];
                        alignas(8) unsigned int pb_39[2];
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 28], vals_4[_lp*2+1 + 28]));
                            pa_39[_lp] = *(uint32_t*)&_bf2;
                        }
                        #pragma unroll
                        for (int _lp = 0; _lp < 2; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(vals_4[_lp*2 + 60], vals_4[_lp*2+1 + 60]));
                            pb_39[_lp] = *(uint32_t*)&_bf2;
                        }
                        uint32_t _stmatrix_addr_417 = static_cast<uint32_t>(buf_4 + (unsigned int)((56 + (lane_2 & 7)) * 272 + (warp * 32 + (lane_2 >> 3) * 8) * 2));
                        asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(_stmatrix_addr_417), "r"(*reinterpret_cast<const uint32_t*>(&pa_39[0])), "r"(*reinterpret_cast<const uint32_t*>(&pa_39[1])), "r"(*reinterpret_cast<const uint32_t*>(&pb_39[0])), "r"(*reinterpret_cast<const uint32_t*>(&pb_39[1]))
                            : "memory");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 128;" ::: "memory");
                        unsigned long long d64_4 = 0ull;
                        int tqd_4 = 192 + warp * 16 + (lane_2 & 15);
                        if (tqd_4 < valid && (lane_2 >> 4 ^ 1) == 0) {
                            int llo_4 = (int)(lrec[3] & 4294967295ll);
                            int lrank_4 = cake_floor_mod<int>(llo_4 >> 24 & 255, mega_pg_world);
                            unsigned long long lbase_4 = peer_base[0];
                            if (lrank_4 == 1) {
                                lbase_4 = peer_base[1];
                            }
                            if (lrank_4 == 2) {
                                lbase_4 = peer_base[2];
                            }
                            if (lrank_4 == 3) {
                                lbase_4 = peer_base[3];
                            }
                            if (lrank_4 == 4) {
                                lbase_4 = peer_base[4];
                            }
                            if (lrank_4 == 5) {
                                lbase_4 = peer_base[5];
                            }
                            if (lrank_4 == 6) {
                                lbase_4 = peer_base[6];
                            }
                            if (lrank_4 == 7) {
                                lbase_4 = peer_base[7];
                            }
                            d64_4 = lbase_4 + (unsigned long long)(((llo_4 & 65535) * 6 + (llo_4 >> 16 & 255)) * 7168 + h0_1) * 2ull;
                        }
                        if (d64_4 != 0ull) {
                            int row_4 = warp * 16 + (lane_2 & 15);
                            unsigned int src_4 = buf_4 + (unsigned int)(row_4 * 272);
                            {
                                void* _cpbulk_dst_418 = reinterpret_cast<void*>(reinterpret_cast<uint8_t*>(d64_4));
                                asm volatile(
                                    "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                    :: "l"(_cpbulk_dst_418), "r"(src_4), "r"((uint32_t)(256))
                                    : "memory");
                            }
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    } else {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                        :: "r"((ce_addr + (cst) * 8) & 0xFEFFFFFF) : "memory");
                    cst += 1;
                    if (cst == 2) { cst = 0; _phase_cf ^= 1; }
                }
                nit = nit + 1;
            }
            asm volatile("cp.async.bulk.wait_group 0;");
            asm volatile("barrier.sync 4, 288;" ::: "memory");
        }
    }
    // ---- Role: mma ----
    if (warp == 4) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // mma_main
            unsigned int stage = 0;
            unsigned int cst_1 = 0;
            unsigned int ost = 0;
            unsigned int _phase_lo = 1;
            ost += 1;
            if (ost == 2) { ost = 0; _phase_lo ^= 1; }
            alignas(8) int merged[1];
            merged[0] = 0;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            unsigned int wst_1 = 0;
            alignas(8) int no_pend_1[1];
            unsigned int _phase_work_full_1 = 0;
            unsigned int _phase_ce = 1;
            unsigned int _phase_tf = 0;
            unsigned int _phase_af = 0;
            unsigned int _phase_work_empty = 1;
            if (cta_rank == 0) {
                int nit_1 = 0;
                int part_1 = 0;
                int _min_2_1 = ((expert_counts[0]) < (1) ? (expert_counts[0]) : (1));
                int _max_1_1 = ((expert_counts[0] + 191 >> 8) > (_min_2_1) ? (expert_counts[0] + 191 >> 8) : (_min_2_1));
                part_1 = part_1 + _max_1_1;
                int _min_4_1 = ((expert_counts[1]) < (1) ? (expert_counts[1]) : (1));
                int _max_3_1 = ((expert_counts[1] + 191 >> 8) > (_min_4_1) ? (expert_counts[1] + 191 >> 8) : (_min_4_1));
                part_1 = part_1 + _max_3_1;
                int _min_6_1 = ((expert_counts[2]) < (1) ? (expert_counts[2]) : (1));
                int _max_5_1 = ((expert_counts[2] + 191 >> 8) > (_min_6_1) ? (expert_counts[2] + 191 >> 8) : (_min_6_1));
                part_1 = part_1 + _max_5_1;
                int _min_8_1 = ((expert_counts[3]) < (1) ? (expert_counts[3]) : (1));
                int _max_7_1 = ((expert_counts[3] + 191 >> 8) > (_min_8_1) ? (expert_counts[3] + 191 >> 8) : (_min_8_1));
                part_1 = part_1 + _max_7_1;
                int _min_10_1 = ((expert_counts[4]) < (1) ? (expert_counts[4]) : (1));
                int _max_9_1 = ((expert_counts[4] + 191 >> 8) > (_min_10_1) ? (expert_counts[4] + 191 >> 8) : (_min_10_1));
                part_1 = part_1 + _max_9_1;
                int _min_12_1 = ((expert_counts[5]) < (1) ? (expert_counts[5]) : (1));
                int _max_11_1 = ((expert_counts[5] + 191 >> 8) > (_min_12_1) ? (expert_counts[5] + 191 >> 8) : (_min_12_1));
                part_1 = part_1 + _max_11_1;
                int _min_14_1 = ((expert_counts[6]) < (1) ? (expert_counts[6]) : (1));
                int _max_13_1 = ((expert_counts[6] + 191 >> 8) > (_min_14_1) ? (expert_counts[6] + 191 >> 8) : (_min_14_1));
                part_1 = part_1 + _max_13_1;
                int _min_16_1 = ((expert_counts[7]) < (1) ? (expert_counts[7]) : (1));
                int _max_15_1 = ((expert_counts[7] + 191 >> 8) > (_min_16_1) ? (expert_counts[7] + 191 >> 8) : (_min_16_1));
                part_1 = part_1 + _max_15_1;
                int _min_18_1 = ((expert_counts[8]) < (1) ? (expert_counts[8]) : (1));
                int _max_17_1 = ((expert_counts[8] + 191 >> 8) > (_min_18_1) ? (expert_counts[8] + 191 >> 8) : (_min_18_1));
                part_1 = part_1 + _max_17_1;
                int _min_20_1 = ((expert_counts[9]) < (1) ? (expert_counts[9]) : (1));
                int _max_19_1 = ((expert_counts[9] + 191 >> 8) > (_min_20_1) ? (expert_counts[9] + 191 >> 8) : (_min_20_1));
                part_1 = part_1 + _max_19_1;
                int _min_22_1 = ((expert_counts[10]) < (1) ? (expert_counts[10]) : (1));
                int _max_21_1 = ((expert_counts[10] + 191 >> 8) > (_min_22_1) ? (expert_counts[10] + 191 >> 8) : (_min_22_1));
                part_1 = part_1 + _max_21_1;
                int _min_24_1 = ((expert_counts[11]) < (1) ? (expert_counts[11]) : (1));
                int _max_23_1 = ((expert_counts[11] + 191 >> 8) > (_min_24_1) ? (expert_counts[11] + 191 >> 8) : (_min_24_1));
                part_1 = part_1 + _max_23_1;
                int total_1 = part_1 * 52;
                int lag_s_1 = 5;
                int ticket_1 = 0;
                int s_1 = 0;
                int sb_1 = 0;
                int count1_1 = expert_counts[0];
                int count2_1 = 0;
                int _min_26_1 = ((count1_1) < (1) ? (count1_1) : (1));
                int _max_25_1 = ((count1_1 + 191 >> 8) > (_min_26_1) ? (count1_1 + 191 >> 8) : (_min_26_1));
                int n1_1 = _max_25_1 * 24;
                int n2_1 = 0;
                int d1_2 = 0;
                int f1_1 = 0;
                int b1_1 = 0;
                int d2_2 = 0;
                int f2_1 = 0;
                int b2_1 = 0;
                #pragma unroll 1
                for (int it_1 = 0; it_1 < total_1 + 1; it_1++) {
                    mbarrier_wait(work_full_addr + (wst_1) * 8, _phase_work_full_1);
                    ticket_1 = (int)work_cells[wst_1 * 4];
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                        "}"
                        :: "r"(work_empty_addr + (wst_1) * 8), "r"(1), "r"((uint32_t)(1 + (ticket_1 >> 31))) : "memory");
                    wst_1 += 1;
                    if (wst_1 == 4) { wst_1 = 0; _phase_work_full_1 ^= 1; _phase_work_empty ^= 1; }
                    if (ticket_1 >= total_1) {
                        break;
                    }
                    while (ticket_1 >= sb_1 + n1_1 + n2_1) {
                        sb_1 = sb_1 + n1_1 + n2_1;
                        d1_2 = d1_2 + (count1_1 + 63 & -64);
                        f1_1 = f1_1 + (count1_1 + 127 & -128);
                        int _min_28_1 = ((count1_1) < (1) ? (count1_1) : (1));
                        int _max_27_1 = ((count1_1 + 191 >> 8) > (_min_28_1) ? (count1_1 + 191 >> 8) : (_min_28_1));
                        b1_1 = b1_1 + _max_27_1;
                        d2_2 = d2_2 + (count2_1 + 63 & -64);
                        f2_1 = f2_1 + (count2_1 + 127 & -128);
                        int _min_30_1 = ((count2_1) < (1) ? (count2_1) : (1));
                        int _max_29_1 = ((count2_1 + 191 >> 8) > (_min_30_1) ? (count2_1 + 191 >> 8) : (_min_30_1));
                        b2_1 = b2_1 + _max_29_1;
                        s_1 = s_1 + 1;
                        count1_1 = 0;
                        if (s_1 < 12) {
                            count1_1 = expert_counts[s_1];
                        }
                        count2_1 = 0;
                        if (s_1 >= lag_s_1) {
                            count2_1 = expert_counts[s_1 - lag_s_1];
                        }
                        int _min_32_1 = ((count1_1) < (1) ? (count1_1) : (1));
                        int _max_31_1 = ((count1_1 + 191 >> 8) > (_min_32_1) ? (count1_1 + 191 >> 8) : (_min_32_1));
                        n1_1 = _max_31_1 * 24;
                        int _min_34_1 = ((count2_1) < (1) ? (count2_1) : (1));
                        int _max_33_1 = ((count2_1 + 191 >> 8) > (_min_34_1) ? (count2_1 + 191 >> 8) : (_min_34_1));
                        n2_1 = _max_33_1 * 28;
                    }
                    int i_1 = ticket_1 - sb_1;
                    int n_1 = n1_1 + n2_1;
                    int k2_1 = i_1 * n2_1 / n_1;
                    int ph_1 = (i_1 + 1) * n2_1 / n_1 - k2_1;
                    int e_1 = s_1;
                    int local_1 = i_1 - k2_1;
                    int db_1 = d1_2;
                    int fb_1 = f1_1;
                    int bb_1 = b1_1;
                    int cnt_1 = count1_1;
                    int m_1 = 24;
                    int block_1 = local_1 / m_1;
                    int m_pair_1 = local_1 - block_1 * m_1;
                    if (ph_1 != 0) {
                        e_1 = s_1 - lag_s_1;
                        local_1 = k2_1;
                        db_1 = d2_2;
                        fb_1 = f2_1;
                        bb_1 = b2_1;
                        cnt_1 = count2_1;
                        int _min_35_1 = ((count2_1) < (1) ? (count2_1) : (1));
                        int nb_1 = ((count2_1 + 191 >> 8) > (_min_35_1) ? (count2_1 + 191 >> 8) : (_min_35_1));
                        m_pair_1 = local_1 / nb_1;
                        block_1 = local_1 - m_pair_1 * nb_1;
                    }
                    int valid_1 = ((cnt_1 - block_1 * 256) < (256) ? (cnt_1 - block_1 * 256) : (256));
                    int _min_37_1 = ((cnt_1) < (1) ? (cnt_1) : (1));
                    int _max_36_1 = ((cnt_1 + 191 >> 8) > (_min_37_1) ? (cnt_1 + 191 >> 8) : (_min_37_1));
                    if (block_1 == _max_36_1 - 1) {
                        valid_1 = cnt_1 - block_1 * 256;
                    }
                    if (ph_1 == 0) {
                        if (cta_rank == 0) {
                            int _min_38 = ((valid_1) < (256) ? (valid_1) : (256));
                            int n_rt = _min_38 + 15 & -16;
                            int _max_39 = ((valid_1 - 256) > (0) ? (valid_1 - 256) : (0));
                            int n_t = _max_39 + 15 & -16;
                            mbarrier_wait(ce_addr + (cst_1) * 8, _phase_ce);
                            if (merged[0] != 0) {
                                mbarrier_wait(tf_addr, _phase_tf);
                                _phase_tf ^= 1;
                            }
                            if (n_t > 0) {
                                mbarrier_wait(lo_addr + (ost) * 8, _phase_lo);
                            }
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            unsigned int acc_col_2 = cst_1 * 256;
                            unsigned int t_col_1 = (cst_1 ^ 1) * 256;
                            if (n_rt <= 128) {
                                #pragma unroll 1
                                for (int kt = 0; kt < 28; kt++) {
                                    mbarrier_wait(af_addr + (stage) * 8, _phase_af);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    uint32_t _elected_40 = elect_sync();
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_41 = ((((uint64_t)(sm_sfa_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512)), "l"(_tcgen05_cp_desc_41), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_42 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 4)), "l"(_tcgen05_cp_desc_42), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_43 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 8)), "l"(_tcgen05_cp_desc_43), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_44 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 12)), "l"(_tcgen05_cp_desc_44), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_45 = ((((uint64_t)(sm_sfb_addr + stage * 4096)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_45), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_46 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_46), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_47 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_47), "r"(_elected_40)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_48 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_48), "r"(_elected_40)
                                            : "memory");
                                    }
                                    int a_lo_0 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_0 = make_warp_uniform((((sm_b_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_0) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_0) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_2)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt == 0) ? 0 : 1));
                                        }
                                    }
                                    int a_lo_1 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_1 = make_warp_uniform((((sm_b_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_1) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_1) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_2)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 8 + 0, 1);
                                        }
                                    }
                                    if (n_t > 0) {
                                        uint32_t _elected_49 = elect_sync();
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_50 = ((((uint64_t)(sm_sfbt_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_50), "r"(_elected_49)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_51 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_51), "r"(_elected_49)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_52 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_52), "r"(_elected_49)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_53 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_53), "r"(_elected_49)
                                                : "memory");
                                        }
                                        int ta_lo_0 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_0 = make_warp_uniform((((sm_bt_addr) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_0) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_0) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_1)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt == 0) ? 0 : 1));
                                            }
                                        }
                                        int ta_lo_1 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_1 = make_warp_uniform((((sm_bt_addr + 64) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_1) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_1) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_1)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 8 + 0, 1);
                                            }
                                        }
                                    }
                                    elect_commit_cg2_multicast(ae_addr + (stage) * 8, (uint16_t)(3));
                                    stage += 1;
                                    if (stage == 6) { stage = 0; _phase_af ^= 1; }
                                }
                            } else {
                                #pragma unroll 1
                                for (int kt_1 = 0; kt_1 < 28; kt_1++) {
                                    mbarrier_wait(af_addr + (stage) * 8, _phase_af);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    uint32_t _elected_54 = elect_sync();
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_55 = ((((uint64_t)(sm_sfa_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512)), "l"(_tcgen05_cp_desc_55), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_56 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 4)), "l"(_tcgen05_cp_desc_56), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_57 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 8)), "l"(_tcgen05_cp_desc_57), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_58 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 12)), "l"(_tcgen05_cp_desc_58), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_59 = ((((uint64_t)(sm_sfb_addr + stage * 4096)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_59), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_60 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_60), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_61 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_61), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_62 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 2560)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_62), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_63 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 16)), "l"(_tcgen05_cp_desc_63), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_64 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 3072)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 20)), "l"(_tcgen05_cp_desc_64), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_65 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 24)), "l"(_tcgen05_cp_desc_65), "r"(_elected_54)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_66 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 3584)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 28)), "l"(_tcgen05_cp_desc_66), "r"(_elected_54)
                                            : "memory");
                                    }
                                    int a_lo_2 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_2 = make_warp_uniform((((sm_b_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_2) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_2) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_2)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt_1 == 0) ? 0 : 1));
                                        }
                                    }
                                    int a_lo_3 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_3 = make_warp_uniform((((sm_b_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_3) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_3) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_2)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 16 + 0, 1);
                                        }
                                    }
                                    if (n_t > 0) {
                                        uint32_t _elected_67 = elect_sync();
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_68 = ((((uint64_t)(sm_sfbt_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_68), "r"(_elected_67)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_69 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_69), "r"(_elected_67)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_70 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_70), "r"(_elected_67)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_71 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_71), "r"(_elected_67)
                                                : "memory");
                                        }
                                        int ta_lo_2 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_2 = make_warp_uniform((((sm_bt_addr) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_2) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_2) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_1)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt_1 == 0) ? 0 : 1));
                                            }
                                        }
                                        int ta_lo_3 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_3 = make_warp_uniform((((sm_bt_addr + 64) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_3) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_3) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_1)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 8 + 0, 1);
                                            }
                                        }
                                    }
                                    elect_commit_cg2_multicast(ae_addr + (stage) * 8, (uint16_t)(3));
                                    stage += 1;
                                    if (stage == 6) { stage = 0; _phase_af ^= 1; }
                                }
                            }
                            elect_commit_cg2_multicast(cf_addr + (cst_1) * 8, (uint16_t)(3));
                            cst_1 += 1;
                            if (cst_1 == 2) { cst_1 = 0; _phase_ce ^= 1; }
                            ost += 1;
                            if (ost == 2) { ost = 0; _phase_lo ^= 1; }
                            merged[0] = 0;
                            if (n_t > 0) {
                                merged[0] = 1;
                            }
                        }
                    }
                    if (ph_1 == 1) {
                        if (cta_rank == 0) {
                            int _min_72 = ((valid_1) < (256) ? (valid_1) : (256));
                            int n_rt_1 = _min_72 + 15 & -16;
                            int _max_73 = ((valid_1 - 256) > (0) ? (valid_1 - 256) : (0));
                            int n_t_1 = _max_73 + 15 & -16;
                            mbarrier_wait(ce_addr + (cst_1) * 8, _phase_ce);
                            if (merged[0] != 0) {
                                mbarrier_wait(tf_addr, _phase_tf);
                                _phase_tf ^= 1;
                            }
                            if (n_t_1 > 0) {
                                mbarrier_wait(lo_addr + (ost) * 8, _phase_lo);
                            }
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            unsigned int acc_col_3 = cst_1 * 256;
                            unsigned int t_col_2 = (cst_1 ^ 1) * 256;
                            if (n_rt_1 <= 128) {
                                #pragma unroll 1
                                for (int kt_2 = 0; kt_2 < 12; kt_2++) {
                                    mbarrier_wait(af_addr + (stage) * 8, _phase_af);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    uint32_t _elected_74 = elect_sync();
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_75 = ((((uint64_t)(sm_sfa_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512)), "l"(_tcgen05_cp_desc_75), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_76 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 4)), "l"(_tcgen05_cp_desc_76), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_77 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 8)), "l"(_tcgen05_cp_desc_77), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_78 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 12)), "l"(_tcgen05_cp_desc_78), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_79 = ((((uint64_t)(sm_sfb_addr + stage * 4096)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_79), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_80 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_80), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_81 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_81), "r"(_elected_74)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_82 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_82), "r"(_elected_74)
                                            : "memory");
                                    }
                                    int a_lo_4 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_4 = make_warp_uniform((((sm_b_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_4) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_4) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_3)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt_1) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt_2 == 0) ? 0 : 1));
                                        }
                                    }
                                    int a_lo_5 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_5 = make_warp_uniform((((sm_b_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_5) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_5) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_3)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt_1) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 8 + 0, 1);
                                        }
                                    }
                                    if (n_t_1 > 0) {
                                        uint32_t _elected_83 = elect_sync();
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_84 = ((((uint64_t)(sm_sfbt_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_84), "r"(_elected_83)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_85 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_85), "r"(_elected_83)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_86 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_86), "r"(_elected_83)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_87 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_87), "r"(_elected_83)
                                                : "memory");
                                        }
                                        int ta_lo_4 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_4 = make_warp_uniform((((sm_bt_addr) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_4) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_4) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_2)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t_1) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt_2 == 0) ? 0 : 1));
                                            }
                                        }
                                        int ta_lo_5 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_5 = make_warp_uniform((((sm_bt_addr + 64) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_5) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_5) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_2)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t_1) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 8 + 0, 1);
                                            }
                                        }
                                    }
                                    elect_commit_cg2_multicast(ae_addr + (stage) * 8, (uint16_t)(3));
                                    stage += 1;
                                    if (stage == 6) { stage = 0; _phase_af ^= 1; }
                                }
                            } else {
                                #pragma unroll 1
                                for (int kt_3 = 0; kt_3 < 12; kt_3++) {
                                    mbarrier_wait(af_addr + (stage) * 8, _phase_af);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    uint32_t _elected_88 = elect_sync();
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_89 = ((((uint64_t)(sm_sfa_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512)), "l"(_tcgen05_cp_desc_89), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_90 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 4)), "l"(_tcgen05_cp_desc_90), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_91 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 8)), "l"(_tcgen05_cp_desc_91), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_92 = ((((uint64_t)(sm_sfa_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 512 + 12)), "l"(_tcgen05_cp_desc_92), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_93 = ((((uint64_t)(sm_sfb_addr + stage * 4096)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_93), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_94 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_94), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_95 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_95), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_96 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 2560)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_96), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_97 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 16)), "l"(_tcgen05_cp_desc_97), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_98 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 3072)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 20)), "l"(_tcgen05_cp_desc_98), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_99 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 24)), "l"(_tcgen05_cp_desc_99), "r"(_elected_88)
                                            : "memory");
                                    }
                                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                    #endif
                                    {
                                        uint64_t _tcgen05_cp_desc_100 = ((((uint64_t)(sm_sfb_addr + stage * 4096 + 3584)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                        asm volatile(
                                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                            "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                            :: "r"((uint32_t)(taddr + 528 + 28)), "l"(_tcgen05_cp_desc_100), "r"(_elected_88)
                                            : "memory");
                                    }
                                    int a_lo_6 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_6 = make_warp_uniform((((sm_b_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_6) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_6) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_3)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt_1) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt_3 == 0) ? 0 : 1));
                                        }
                                    }
                                    int a_lo_7 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    int b_lo_7 = make_warp_uniform((((sm_b_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                    if (elect_sync()) {
                                        {
                                            uint64_t a_desc = ((uint64_t)(uint32_t)a_lo_7) | ((uint64_t)0x40004040 << 32);
                                            uint64_t b_desc = ((uint64_t)(uint32_t)b_lo_7) | ((uint64_t)0x40004040 << 32);

                                            tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (acc_col_3)), a_desc + 0, b_desc + 0,
                                                ((0x10401488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_rt_1) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 16 + 0, 1);
                                        }
                                    }
                                    if (n_t_1 > 0) {
                                        uint32_t _elected_101 = elect_sync();
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_102 = ((((uint64_t)(sm_sfbt_addr + stage * 2048)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528)), "l"(_tcgen05_cp_desc_102), "r"(_elected_101)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_103 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 512)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 4)), "l"(_tcgen05_cp_desc_103), "r"(_elected_101)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_104 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1024)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 8)), "l"(_tcgen05_cp_desc_104), "r"(_elected_101)
                                                : "memory");
                                        }
                                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                                        #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                                        #endif
                                        {
                                            uint64_t _tcgen05_cp_desc_105 = ((((uint64_t)(sm_sfbt_addr + stage * 2048 + 1536)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(0)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(128)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (0ULL << 61ULL);
                                            asm volatile(
                                                "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                                                "@leader tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t}\n"
                                                :: "r"((uint32_t)(taddr + 528 + 12)), "l"(_tcgen05_cp_desc_105), "r"(_elected_101)
                                                : "memory");
                                        }
                                        int ta_lo_6 = make_warp_uniform((((sm_a_addr) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_6 = make_warp_uniform((((sm_bt_addr) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_6) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_6) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_2)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t_1) >> 3) << 17)), tm_sfa + 0 + 0, tm_sfb + 0 + 0, ((kt_3 == 0) ? 0 : 1));
                                            }
                                        }
                                        int ta_lo_7 = make_warp_uniform((((sm_a_addr + 64) >> 4) & 0x7FFF) + (stage) * 1024);
                                        int tb_lo_7 = make_warp_uniform((((sm_bt_addr + 64) >> 4) & 0x7FFF) + (stage) * 256);
                                        if (elect_sync()) {
                                            {
                                                uint64_t a_desc = ((uint64_t)(uint32_t)ta_lo_7) | ((uint64_t)0x40004040 << 32);
                                                uint64_t b_desc = ((uint64_t)(uint32_t)tb_lo_7) | ((uint64_t)0x40004040 << 32);

                                                tcgen05_mma_mxf4nvf4_bs_block16_k128_cta2((accum + (t_col_2)), a_desc + 0, b_desc + 0,
                                                    ((0x10101488U & ~(0x3fU << 17)) | ((static_cast<uint32_t>(n_t_1) >> 3) << 17)), tm_sfa + 8 + 0, tm_sfb + 8 + 0, 1);
                                            }
                                        }
                                    }
                                    elect_commit_cg2_multicast(ae_addr + (stage) * 8, (uint16_t)(3));
                                    stage += 1;
                                    if (stage == 6) { stage = 0; _phase_af ^= 1; }
                                }
                            }
                            elect_commit_cg2_multicast(cf_addr + (cst_1) * 8, (uint16_t)(3));
                            cst_1 += 1;
                            if (cst_1 == 2) { cst_1 = 0; _phase_ce ^= 1; }
                            ost += 1;
                            if (ost == 2) { ost = 0; _phase_lo ^= 1; }
                            merged[0] = 0;
                            if (n_t_1 > 0) {
                                merged[0] = 1;
                            }
                        }
                    }
                    nit_1 = nit_1 + 1;
                }
            } else {
                int part_2 = 0;
                int _min_107 = ((expert_counts[0]) < (1) ? (expert_counts[0]) : (1));
                int _max_106 = ((expert_counts[0] + 191 >> 8) > (_min_107) ? (expert_counts[0] + 191 >> 8) : (_min_107));
                part_2 = part_2 + _max_106;
                int _min_109 = ((expert_counts[1]) < (1) ? (expert_counts[1]) : (1));
                int _max_108 = ((expert_counts[1] + 191 >> 8) > (_min_109) ? (expert_counts[1] + 191 >> 8) : (_min_109));
                part_2 = part_2 + _max_108;
                int _min_111 = ((expert_counts[2]) < (1) ? (expert_counts[2]) : (1));
                int _max_110 = ((expert_counts[2] + 191 >> 8) > (_min_111) ? (expert_counts[2] + 191 >> 8) : (_min_111));
                part_2 = part_2 + _max_110;
                int _min_113 = ((expert_counts[3]) < (1) ? (expert_counts[3]) : (1));
                int _max_112 = ((expert_counts[3] + 191 >> 8) > (_min_113) ? (expert_counts[3] + 191 >> 8) : (_min_113));
                part_2 = part_2 + _max_112;
                int _min_115 = ((expert_counts[4]) < (1) ? (expert_counts[4]) : (1));
                int _max_114 = ((expert_counts[4] + 191 >> 8) > (_min_115) ? (expert_counts[4] + 191 >> 8) : (_min_115));
                part_2 = part_2 + _max_114;
                int _min_117 = ((expert_counts[5]) < (1) ? (expert_counts[5]) : (1));
                int _max_116 = ((expert_counts[5] + 191 >> 8) > (_min_117) ? (expert_counts[5] + 191 >> 8) : (_min_117));
                part_2 = part_2 + _max_116;
                int _min_119 = ((expert_counts[6]) < (1) ? (expert_counts[6]) : (1));
                int _max_118 = ((expert_counts[6] + 191 >> 8) > (_min_119) ? (expert_counts[6] + 191 >> 8) : (_min_119));
                part_2 = part_2 + _max_118;
                int _min_121 = ((expert_counts[7]) < (1) ? (expert_counts[7]) : (1));
                int _max_120 = ((expert_counts[7] + 191 >> 8) > (_min_121) ? (expert_counts[7] + 191 >> 8) : (_min_121));
                part_2 = part_2 + _max_120;
                int _min_123 = ((expert_counts[8]) < (1) ? (expert_counts[8]) : (1));
                int _max_122 = ((expert_counts[8] + 191 >> 8) > (_min_123) ? (expert_counts[8] + 191 >> 8) : (_min_123));
                part_2 = part_2 + _max_122;
                int _min_125 = ((expert_counts[9]) < (1) ? (expert_counts[9]) : (1));
                int _max_124 = ((expert_counts[9] + 191 >> 8) > (_min_125) ? (expert_counts[9] + 191 >> 8) : (_min_125));
                part_2 = part_2 + _max_124;
                int _min_127 = ((expert_counts[10]) < (1) ? (expert_counts[10]) : (1));
                int _max_126 = ((expert_counts[10] + 191 >> 8) > (_min_127) ? (expert_counts[10] + 191 >> 8) : (_min_127));
                part_2 = part_2 + _max_126;
                int _min_129 = ((expert_counts[11]) < (1) ? (expert_counts[11]) : (1));
                int _max_128 = ((expert_counts[11] + 191 >> 8) > (_min_129) ? (expert_counts[11] + 191 >> 8) : (_min_129));
                part_2 = part_2 + _max_128;
                int total_2 = part_2 * 52;
                #pragma unroll 1
                for (int _c = 0; _c < total_2 + 1; _c++) {
                    mbarrier_wait_cluster_hint(work_empty_addr + (wst_1) * 8, _phase_work_empty, 10000000);
                    int got = 0;
                    if (elect_sync()) {
                        unsigned int claimed = atomicAdd(&sync_words[1], 1);
                        work_cells[wst_1 * 4] = claimed;
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (wst_1) * 8), "r"(0), "r"((uint32_t)(4)) : "memory");
                        uint32_t _cluster_mapa_130;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_cluster_mapa_130) : "r"(work_cells_addr + wst_1 * 16), "r"(0));
                        uint32_t _mbar_peer_131;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_131) : "r"(work_full_addr + (wst_1) * 8), "r"(0));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                            :: "r"(_cluster_mapa_130), "r"(claimed), "r"(_mbar_peer_131) : "memory");
                        mbarrier_arrive(work_full_addr + (wst_1) * 8);
                        got = (int)claimed;
                    }
                    int _shfl_sync_132 = __shfl_sync(0xFFFFFFFF, got, 0);
                    got = _shfl_sync_132;
                    wst_1 += 1;
                    if (wst_1 == 4) { wst_1 = 0; _phase_work_full_1 ^= 1; _phase_work_empty ^= 1; }
                    if (got >= total_2) {
                        break;
                    }
                }
                #pragma unroll 1
                for (int _d = 0; _d < 4; _d++) {
                    mbarrier_wait_cluster_hint(work_empty_addr + (wst_1) * 8, _phase_work_empty, 10000000);
                    wst_1 += 1;
                    if (wst_1 == 4) { wst_1 = 0; _phase_work_full_1 ^= 1; _phase_work_empty ^= 1; }
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
        }
    }
    // ---- Role: tma_a ----
    if (warp == 5) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // tma_a_main
            unsigned int stage_1 = 0;
            int cta_1 = cta_rank;
            if (elect_sync()) {
                #pragma unroll 1
                for (int t_1 = bid; t_1 < 2688; t_1 += num_bids) {
                    int we = t_1 / 1344;
                    int wr = t_1 / 28 % 48;
                    int wk = t_1 % 28;
                    asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&W1))), "r"((int)(wk * 256)), "r"((int)(wr * 128)), "r"((int)(we)) : "memory");
                    asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];" :: "l"((uint64_t)((&S1))), "r"((int)(0)), "r"((int)(wk * 4)), "r"((int)(wr)), "r"((int)(we)) : "memory");
                }
            }
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            unsigned int wst_2 = 0;
            alignas(8) int no_pend_2[1];
            int ait = 0;
            int part_3 = 0;
            int _min_2_2 = ((expert_counts[0]) < (1) ? (expert_counts[0]) : (1));
            int _max_1_2 = ((expert_counts[0] + 191 >> 8) > (_min_2_2) ? (expert_counts[0] + 191 >> 8) : (_min_2_2));
            part_3 = part_3 + _max_1_2;
            int _min_4_2 = ((expert_counts[1]) < (1) ? (expert_counts[1]) : (1));
            int _max_3_2 = ((expert_counts[1] + 191 >> 8) > (_min_4_2) ? (expert_counts[1] + 191 >> 8) : (_min_4_2));
            part_3 = part_3 + _max_3_2;
            int _min_6_2 = ((expert_counts[2]) < (1) ? (expert_counts[2]) : (1));
            int _max_5_2 = ((expert_counts[2] + 191 >> 8) > (_min_6_2) ? (expert_counts[2] + 191 >> 8) : (_min_6_2));
            part_3 = part_3 + _max_5_2;
            int _min_8_2 = ((expert_counts[3]) < (1) ? (expert_counts[3]) : (1));
            int _max_7_2 = ((expert_counts[3] + 191 >> 8) > (_min_8_2) ? (expert_counts[3] + 191 >> 8) : (_min_8_2));
            part_3 = part_3 + _max_7_2;
            int _min_10_2 = ((expert_counts[4]) < (1) ? (expert_counts[4]) : (1));
            int _max_9_2 = ((expert_counts[4] + 191 >> 8) > (_min_10_2) ? (expert_counts[4] + 191 >> 8) : (_min_10_2));
            part_3 = part_3 + _max_9_2;
            int _min_12_2 = ((expert_counts[5]) < (1) ? (expert_counts[5]) : (1));
            int _max_11_2 = ((expert_counts[5] + 191 >> 8) > (_min_12_2) ? (expert_counts[5] + 191 >> 8) : (_min_12_2));
            part_3 = part_3 + _max_11_2;
            int _min_14_2 = ((expert_counts[6]) < (1) ? (expert_counts[6]) : (1));
            int _max_13_2 = ((expert_counts[6] + 191 >> 8) > (_min_14_2) ? (expert_counts[6] + 191 >> 8) : (_min_14_2));
            part_3 = part_3 + _max_13_2;
            int _min_16_2 = ((expert_counts[7]) < (1) ? (expert_counts[7]) : (1));
            int _max_15_2 = ((expert_counts[7] + 191 >> 8) > (_min_16_2) ? (expert_counts[7] + 191 >> 8) : (_min_16_2));
            part_3 = part_3 + _max_15_2;
            int _min_18_2 = ((expert_counts[8]) < (1) ? (expert_counts[8]) : (1));
            int _max_17_2 = ((expert_counts[8] + 191 >> 8) > (_min_18_2) ? (expert_counts[8] + 191 >> 8) : (_min_18_2));
            part_3 = part_3 + _max_17_2;
            int _min_20_2 = ((expert_counts[9]) < (1) ? (expert_counts[9]) : (1));
            int _max_19_2 = ((expert_counts[9] + 191 >> 8) > (_min_20_2) ? (expert_counts[9] + 191 >> 8) : (_min_20_2));
            part_3 = part_3 + _max_19_2;
            int _min_22_2 = ((expert_counts[10]) < (1) ? (expert_counts[10]) : (1));
            int _max_21_2 = ((expert_counts[10] + 191 >> 8) > (_min_22_2) ? (expert_counts[10] + 191 >> 8) : (_min_22_2));
            part_3 = part_3 + _max_21_2;
            int _min_24_2 = ((expert_counts[11]) < (1) ? (expert_counts[11]) : (1));
            int _max_23_2 = ((expert_counts[11] + 191 >> 8) > (_min_24_2) ? (expert_counts[11] + 191 >> 8) : (_min_24_2));
            part_3 = part_3 + _max_23_2;
            int total_3 = part_3 * 52;
            int lag_s_2 = 5;
            int ticket_2 = 0;
            int s_2 = 0;
            int sb_2 = 0;
            int count1_2 = expert_counts[0];
            int count2_2 = 0;
            int _min_26_2 = ((count1_2) < (1) ? (count1_2) : (1));
            int _max_25_2 = ((count1_2 + 191 >> 8) > (_min_26_2) ? (count1_2 + 191 >> 8) : (_min_26_2));
            int n1_2 = _max_25_2 * 24;
            int n2_2 = 0;
            int d1_0 = 0;
            int f1_2 = 0;
            int b1_2 = 0;
            int d2_0 = 0;
            int f2_2 = 0;
            int b2_2 = 0;
            unsigned int _phase_work_full_2 = 0;
            unsigned int _phase_ae = 1;
            #pragma unroll 1
            for (int it_2 = 0; it_2 < total_3 + 1; it_2++) {
                mbarrier_wait(work_full_addr + (wst_2) * 8, _phase_work_full_2);
                ticket_2 = (int)work_cells[wst_2 * 4];
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wst_2) * 8), "r"(1), "r"((uint32_t)(1 + (ticket_2 >> 31))) : "memory");
                wst_2 += 1;
                if (wst_2 == 4) { wst_2 = 0; _phase_work_full_2 ^= 1; }
                if (ticket_2 >= total_3) {
                    break;
                }
                while (ticket_2 >= sb_2 + n1_2 + n2_2) {
                    sb_2 = sb_2 + n1_2 + n2_2;
                    d1_0 = d1_0 + (count1_2 + 63 & -64);
                    f1_2 = f1_2 + (count1_2 + 127 & -128);
                    int _min_28_2 = ((count1_2) < (1) ? (count1_2) : (1));
                    int _max_27_2 = ((count1_2 + 191 >> 8) > (_min_28_2) ? (count1_2 + 191 >> 8) : (_min_28_2));
                    b1_2 = b1_2 + _max_27_2;
                    d2_0 = d2_0 + (count2_2 + 63 & -64);
                    f2_2 = f2_2 + (count2_2 + 127 & -128);
                    int _min_30_2 = ((count2_2) < (1) ? (count2_2) : (1));
                    int _max_29_2 = ((count2_2 + 191 >> 8) > (_min_30_2) ? (count2_2 + 191 >> 8) : (_min_30_2));
                    b2_2 = b2_2 + _max_29_2;
                    s_2 = s_2 + 1;
                    count1_2 = 0;
                    if (s_2 < 12) {
                        count1_2 = expert_counts[s_2];
                    }
                    count2_2 = 0;
                    if (s_2 >= lag_s_2) {
                        count2_2 = expert_counts[s_2 - lag_s_2];
                    }
                    int _min_32_2 = ((count1_2) < (1) ? (count1_2) : (1));
                    int _max_31_2 = ((count1_2 + 191 >> 8) > (_min_32_2) ? (count1_2 + 191 >> 8) : (_min_32_2));
                    n1_2 = _max_31_2 * 24;
                    int _min_34_2 = ((count2_2) < (1) ? (count2_2) : (1));
                    int _max_33_2 = ((count2_2 + 191 >> 8) > (_min_34_2) ? (count2_2 + 191 >> 8) : (_min_34_2));
                    n2_2 = _max_33_2 * 28;
                }
                int i_2 = ticket_2 - sb_2;
                int n_2 = n1_2 + n2_2;
                int k2_2 = i_2 * n2_2 / n_2;
                int ph_2 = (i_2 + 1) * n2_2 / n_2 - k2_2;
                int e_2 = s_2;
                int local_2 = i_2 - k2_2;
                int db_2 = d1_0;
                int fb_2 = f1_2;
                int bb_2 = b1_2;
                int cnt_2 = count1_2;
                int m_2 = 24;
                int block_2 = local_2 / m_2;
                int m_pair_2 = local_2 - block_2 * m_2;
                if (ph_2 != 0) {
                    e_2 = s_2 - lag_s_2;
                    local_2 = k2_2;
                    db_2 = d2_0;
                    fb_2 = f2_2;
                    bb_2 = b2_2;
                    cnt_2 = count2_2;
                    int _min_35_2 = ((count2_2) < (1) ? (count2_2) : (1));
                    int nb_2 = ((count2_2 + 191 >> 8) > (_min_35_2) ? (count2_2 + 191 >> 8) : (_min_35_2));
                    m_pair_2 = local_2 / nb_2;
                    block_2 = local_2 - m_pair_2 * nb_2;
                }
                int valid_2 = ((cnt_2 - block_2 * 256) < (256) ? (cnt_2 - block_2 * 256) : (256));
                int _min_37_2 = ((cnt_2) < (1) ? (cnt_2) : (1));
                int _max_36_2 = ((cnt_2 + 191 >> 8) > (_min_37_2) ? (cnt_2 + 191 >> 8) : (_min_37_2));
                if (block_2 == _max_36_2 - 1) {
                    valid_2 = cnt_2 - block_2 * 256;
                }
                if (ph_2 == 0) {
                    int row = m_pair_2 * 256 + cta_1 * 128;
                    int atom = m_pair_2 * 2 + cta_1;
                    #pragma unroll 1
                    for (int kt_4 = 0; kt_4 < 28; kt_4++) {
                        mbarrier_wait(ae_addr + (stage_1) * 8, _phase_ae);
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((af_addr + (stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(18432)) : "memory");
                            tma_3d_gmem2smem_cta2(sm_a_addr + stage_1 * 16384, (&W1), kt_4 * 256, row, e_2, ((af_addr + (stage_1) * 8) & 0xFEFFFFFF));
                            tma_4d_gmem2smem_cta2(sm_sfa_addr + stage_1 * 2048, (&S1), 0, kt_4 * 4, atom, e_2, ((af_addr + (stage_1) * 8) & 0xFEFFFFFF));
                        }
                        stage_1 += 1;
                        if (stage_1 == 6) { stage_1 = 0; _phase_ae ^= 1; }
                    }
                }
                if (ph_2 == 1) {
                    int row_5 = m_pair_2 * 256 + cta_1 * 128;
                    int atom_1 = m_pair_2 * 2 + cta_1;
                    #pragma unroll 1
                    for (int kt_5 = 0; kt_5 < 12; kt_5++) {
                        mbarrier_wait(ae_addr + (stage_1) * 8, _phase_ae);
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((af_addr + (stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(18432)) : "memory");
                            tma_3d_gmem2smem_cta2(sm_a_addr + stage_1 * 16384, (&W2), kt_5 * 256, row_5, e_2, ((af_addr + (stage_1) * 8) & 0xFEFFFFFF));
                            tma_4d_gmem2smem_cta2(sm_sfa_addr + stage_1 * 2048, (&S2), 0, kt_5 * 4, atom_1, e_2, ((af_addr + (stage_1) * 8) & 0xFEFFFFFF));
                        }
                        stage_1 += 1;
                        if (stage_1 == 6) { stage_1 = 0; _phase_ae ^= 1; }
                    }
                }
                ait = ait + 1;
            }
            #pragma unroll 1
            for (int _s = 0; _s < 6; _s++) {
                mbarrier_wait(ae_addr + (stage_1) * 8, _phase_ae);
                stage_1 += 1;
                if (stage_1 == 6) { stage_1 = 0; _phase_ae ^= 1; }
            }
        }
    }
    // ---- Role: tma_b ----
    if (warp == 6) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // tma_b_main
            unsigned int stage_2 = 0;
            int cta_2 = cta_rank;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            unsigned int wst_3 = 0;
            alignas(8) int no_pend_3[1];
            int nit_2 = 0;
            int part_4 = 0;
            int _min_2_3 = ((expert_counts[0]) < (1) ? (expert_counts[0]) : (1));
            int _max_1_3 = ((expert_counts[0] + 191 >> 8) > (_min_2_3) ? (expert_counts[0] + 191 >> 8) : (_min_2_3));
            part_4 = part_4 + _max_1_3;
            int _min_4_3 = ((expert_counts[1]) < (1) ? (expert_counts[1]) : (1));
            int _max_3_3 = ((expert_counts[1] + 191 >> 8) > (_min_4_3) ? (expert_counts[1] + 191 >> 8) : (_min_4_3));
            part_4 = part_4 + _max_3_3;
            int _min_6_3 = ((expert_counts[2]) < (1) ? (expert_counts[2]) : (1));
            int _max_5_3 = ((expert_counts[2] + 191 >> 8) > (_min_6_3) ? (expert_counts[2] + 191 >> 8) : (_min_6_3));
            part_4 = part_4 + _max_5_3;
            int _min_8_3 = ((expert_counts[3]) < (1) ? (expert_counts[3]) : (1));
            int _max_7_3 = ((expert_counts[3] + 191 >> 8) > (_min_8_3) ? (expert_counts[3] + 191 >> 8) : (_min_8_3));
            part_4 = part_4 + _max_7_3;
            int _min_10_3 = ((expert_counts[4]) < (1) ? (expert_counts[4]) : (1));
            int _max_9_3 = ((expert_counts[4] + 191 >> 8) > (_min_10_3) ? (expert_counts[4] + 191 >> 8) : (_min_10_3));
            part_4 = part_4 + _max_9_3;
            int _min_12_3 = ((expert_counts[5]) < (1) ? (expert_counts[5]) : (1));
            int _max_11_3 = ((expert_counts[5] + 191 >> 8) > (_min_12_3) ? (expert_counts[5] + 191 >> 8) : (_min_12_3));
            part_4 = part_4 + _max_11_3;
            int _min_14_3 = ((expert_counts[6]) < (1) ? (expert_counts[6]) : (1));
            int _max_13_3 = ((expert_counts[6] + 191 >> 8) > (_min_14_3) ? (expert_counts[6] + 191 >> 8) : (_min_14_3));
            part_4 = part_4 + _max_13_3;
            int _min_16_3 = ((expert_counts[7]) < (1) ? (expert_counts[7]) : (1));
            int _max_15_3 = ((expert_counts[7] + 191 >> 8) > (_min_16_3) ? (expert_counts[7] + 191 >> 8) : (_min_16_3));
            part_4 = part_4 + _max_15_3;
            int _min_18_3 = ((expert_counts[8]) < (1) ? (expert_counts[8]) : (1));
            int _max_17_3 = ((expert_counts[8] + 191 >> 8) > (_min_18_3) ? (expert_counts[8] + 191 >> 8) : (_min_18_3));
            part_4 = part_4 + _max_17_3;
            int _min_20_3 = ((expert_counts[9]) < (1) ? (expert_counts[9]) : (1));
            int _max_19_3 = ((expert_counts[9] + 191 >> 8) > (_min_20_3) ? (expert_counts[9] + 191 >> 8) : (_min_20_3));
            part_4 = part_4 + _max_19_3;
            int _min_22_3 = ((expert_counts[10]) < (1) ? (expert_counts[10]) : (1));
            int _max_21_3 = ((expert_counts[10] + 191 >> 8) > (_min_22_3) ? (expert_counts[10] + 191 >> 8) : (_min_22_3));
            part_4 = part_4 + _max_21_3;
            int _min_24_3 = ((expert_counts[11]) < (1) ? (expert_counts[11]) : (1));
            int _max_23_3 = ((expert_counts[11] + 191 >> 8) > (_min_24_3) ? (expert_counts[11] + 191 >> 8) : (_min_24_3));
            part_4 = part_4 + _max_23_3;
            int total_4 = part_4 * 52;
            int lag_s_3 = 5;
            int ticket_3 = 0;
            int s_3 = 0;
            int sb_3 = 0;
            int count1_3 = expert_counts[0];
            int count2_3 = 0;
            int _min_26_3 = ((count1_3) < (1) ? (count1_3) : (1));
            int _max_25_3 = ((count1_3 + 191 >> 8) > (_min_26_3) ? (count1_3 + 191 >> 8) : (_min_26_3));
            int n1_3 = _max_25_3 * 24;
            int n2_3 = 0;
            int d1_1 = 0;
            int f1_3 = 0;
            int b1_3 = 0;
            int d2_1 = 0;
            int f2_3 = 0;
            int b2_3 = 0;
            unsigned int _phase_work_full_3 = 0;
            unsigned int _phase_ae_1 = 1;
            #pragma unroll 1
            for (int it_3 = 0; it_3 < total_4 + 1; it_3++) {
                mbarrier_wait(work_full_addr + (wst_3) * 8, _phase_work_full_3);
                ticket_3 = (int)work_cells[wst_3 * 4];
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wst_3) * 8), "r"(1), "r"((uint32_t)(1 + (ticket_3 >> 31))) : "memory");
                wst_3 += 1;
                if (wst_3 == 4) { wst_3 = 0; _phase_work_full_3 ^= 1; }
                if (ticket_3 >= total_4) {
                    break;
                }
                while (ticket_3 >= sb_3 + n1_3 + n2_3) {
                    sb_3 = sb_3 + n1_3 + n2_3;
                    d1_1 = d1_1 + (count1_3 + 63 & -64);
                    f1_3 = f1_3 + (count1_3 + 127 & -128);
                    int _min_28_3 = ((count1_3) < (1) ? (count1_3) : (1));
                    int _max_27_3 = ((count1_3 + 191 >> 8) > (_min_28_3) ? (count1_3 + 191 >> 8) : (_min_28_3));
                    b1_3 = b1_3 + _max_27_3;
                    d2_1 = d2_1 + (count2_3 + 63 & -64);
                    f2_3 = f2_3 + (count2_3 + 127 & -128);
                    int _min_30_3 = ((count2_3) < (1) ? (count2_3) : (1));
                    int _max_29_3 = ((count2_3 + 191 >> 8) > (_min_30_3) ? (count2_3 + 191 >> 8) : (_min_30_3));
                    b2_3 = b2_3 + _max_29_3;
                    s_3 = s_3 + 1;
                    count1_3 = 0;
                    if (s_3 < 12) {
                        count1_3 = expert_counts[s_3];
                    }
                    count2_3 = 0;
                    if (s_3 >= lag_s_3) {
                        count2_3 = expert_counts[s_3 - lag_s_3];
                    }
                    int _min_32_3 = ((count1_3) < (1) ? (count1_3) : (1));
                    int _max_31_3 = ((count1_3 + 191 >> 8) > (_min_32_3) ? (count1_3 + 191 >> 8) : (_min_32_3));
                    n1_3 = _max_31_3 * 24;
                    int _min_34_3 = ((count2_3) < (1) ? (count2_3) : (1));
                    int _max_33_3 = ((count2_3 + 191 >> 8) > (_min_34_3) ? (count2_3 + 191 >> 8) : (_min_34_3));
                    n2_3 = _max_33_3 * 28;
                }
                int i_3 = ticket_3 - sb_3;
                int n_3 = n1_3 + n2_3;
                int k2_3 = i_3 * n2_3 / n_3;
                int ph_3 = (i_3 + 1) * n2_3 / n_3 - k2_3;
                int e_3 = s_3;
                int local_3 = i_3 - k2_3;
                int db_3 = d1_1;
                int fb_3 = f1_3;
                int bb_3 = b1_3;
                int cnt_3 = count1_3;
                int m_3 = 24;
                int block_3 = local_3 / m_3;
                int m_pair_3 = local_3 - block_3 * m_3;
                if (ph_3 != 0) {
                    e_3 = s_3 - lag_s_3;
                    local_3 = k2_3;
                    db_3 = d2_1;
                    fb_3 = f2_3;
                    bb_3 = b2_3;
                    cnt_3 = count2_3;
                    int _min_35_3 = ((count2_3) < (1) ? (count2_3) : (1));
                    int nb_3 = ((count2_3 + 191 >> 8) > (_min_35_3) ? (count2_3 + 191 >> 8) : (_min_35_3));
                    m_pair_3 = local_3 / nb_3;
                    block_3 = local_3 - m_pair_3 * nb_3;
                }
                int valid_3 = ((cnt_3 - block_3 * 256) < (256) ? (cnt_3 - block_3 * 256) : (256));
                int _min_37_3 = ((cnt_3) < (1) ? (cnt_3) : (1));
                int _max_36_3 = ((cnt_3 + 191 >> 8) > (_min_37_3) ? (cnt_3 + 191 >> 8) : (_min_37_3));
                if (block_3 == _max_36_3 - 1) {
                    valid_3 = cnt_3 - block_3 * 256;
                }
                if (ph_3 == 0) {
                    int _min_38_1 = ((valid_3) < (256) ? (valid_3) : (256));
                    int n_rt_2 = _min_38_1 + 15 & -16;
                    int row_6 = db_3 + block_3 * 256 + cta_2 * (n_rt_2 / 2);
                    int sf_atom = (fb_3 + block_3 * 256) / 128;
                    int _max_39_1 = ((valid_3 - 256) > (0) ? (valid_3 - 256) : (0));
                    int n_t_2 = _max_39_1 + 15 & -16;
                    int t_row = row_6 + 256 + cta_2 * (n_t_2 / 2 - n_rt_2 / 2);
                    int t_atom = sf_atom + 2;
                    int t_boxes = (n_t_2 / 2 + 15) / 16;
                    unsigned int t_bytes = (unsigned int)(t_boxes * 2048);
                    if (n_t_2 > 0) {
                        t_bytes = t_bytes + 2048;
                    }
                    if (elect_sync()) {
                        {
                        unsigned int _acquire_observed;
                        do {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_acquire_observed) : "l"((reinterpret_cast<unsigned int*>(fc1_ready) + (bb_3 + block_3))) : "memory");
                        } while (static_cast<unsigned int>(_acquire_observed - static_cast<unsigned int>((unsigned int)valid_3)) >= static_cast<unsigned int>(2147483648u));
                        }
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    __syncwarp();
                    int small = 0;
                    int one_atom = 0;
                    if (n_rt_2 <= 32) {
                        small = 1;
                    }
                    if (n_rt_2 <= 128) {
                        one_atom = 1;
                    }
                    unsigned int b_bytes = 16384;
                    if (small != 0) {
                        b_bytes = 2048;
                    }
                    unsigned int sfb_bytes = 4096;
                    if (one_atom != 0) {
                        sfb_bytes = 2048;
                    }
                    #pragma unroll 1
                    for (int kt_6 = 0; kt_6 < 28; kt_6++) {
                        mbarrier_wait(ae_addr + (stage_2) * 8, _phase_ae_1);
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((af_addr + (stage_2) * 8) & 0xFEFFFFFF), "r"((uint32_t)(b_bytes + sfb_bytes + t_bytes)) : "memory");
                            if (small != 0) {
                                tma_2d_gmem2smem_cta2(sm_b_addr + stage_2 * 16384, (&pool_b16), kt_6 * 256, row_6, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            } else {
                                tma_2d_gmem2smem_cta2(sm_b_addr + stage_2 * 16384, (&pool_b), kt_6 * 256, row_6, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            }
                            if (one_atom != 0) {
                                tma_3d_gmem2smem_cta2(sm_sfb_addr + stage_2 * 4096, (&pool_sfb1), 0, kt_6 * 4, sf_atom, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            } else {
                                tma_3d_gmem2smem_cta2(sm_sfb_addr + stage_2 * 4096, (&pool_sfb), 0, kt_6 * 4, sf_atom, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            }
                            if (n_t_2 > 0) {
                                if (0 < t_boxes) {
                                    tma_2d_gmem2smem_cta2(sm_bt_addr + stage_2 * 4096, (&pool_b16), kt_6 * 256, t_row, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                                }
                                if (1 < t_boxes) {
                                    tma_2d_gmem2smem_cta2(sm_bt_addr + stage_2 * 4096 + 2048, (&pool_b16), kt_6 * 256, t_row + 16, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                                }
                                tma_3d_gmem2smem_cta2(sm_sfbt_addr + stage_2 * 2048, (&pool_sfb1), 0, kt_6 * 4, t_atom, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            }
                        }
                        stage_2 += 1;
                        if (stage_2 == 6) { stage_2 = 0; _phase_ae_1 ^= 1; }
                    }
                }
                if (ph_3 == 1) {
                    int _min_40 = ((valid_3) < (256) ? (valid_3) : (256));
                    int n_rt_3 = _min_40 + 15 & -16;
                    int row_7 = db_3 + block_3 * 256 + cta_2 * (n_rt_3 / 2);
                    int sf_atom_1 = (fb_3 + block_3 * 256) / 128;
                    int _max_41 = ((valid_3 - 256) > (0) ? (valid_3 - 256) : (0));
                    int n_t_3 = _max_41 + 15 & -16;
                    int t_row_1 = row_7 + 256 + cta_2 * (n_t_3 / 2 - n_rt_3 / 2);
                    int t_atom_1 = sf_atom_1 + 2;
                    int t_boxes_1 = (n_t_3 / 2 + 15) / 16;
                    unsigned int t_bytes_1 = (unsigned int)(t_boxes_1 * 2048);
                    if (n_t_3 > 0) {
                        t_bytes_1 = t_bytes_1 + 2048;
                    }
                    if (elect_sync()) {
                        {
                        unsigned int _acquire_observed;
                        do {
                        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_acquire_observed) : "l"((reinterpret_cast<unsigned int*>(fc1_done) + (bb_3 + block_3))) : "memory");
                        } while (static_cast<unsigned int>(_acquire_observed - static_cast<unsigned int>(48)) >= static_cast<unsigned int>(2147483648u));
                        }
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                    }
                    __syncwarp();
                    int small_1 = 0;
                    int one_atom_1 = 0;
                    if (n_rt_3 <= 32) {
                        small_1 = 1;
                    }
                    if (n_rt_3 <= 128) {
                        one_atom_1 = 1;
                    }
                    unsigned int b_bytes_1 = 16384;
                    if (small_1 != 0) {
                        b_bytes_1 = 2048;
                    }
                    unsigned int sfb_bytes_1 = 4096;
                    if (one_atom_1 != 0) {
                        sfb_bytes_1 = 2048;
                    }
                    #pragma unroll 1
                    for (int kt_7 = 0; kt_7 < 12; kt_7++) {
                        mbarrier_wait(ae_addr + (stage_2) * 8, _phase_ae_1);
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((af_addr + (stage_2) * 8) & 0xFEFFFFFF), "r"((uint32_t)(b_bytes_1 + sfb_bytes_1 + t_bytes_1)) : "memory");
                            if (small_1 != 0) {
                                tma_2d_gmem2smem_cta2(sm_b_addr + stage_2 * 16384, (&fc1_out_ld16), kt_7 * 256, row_7, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            } else {
                                tma_2d_gmem2smem_cta2(sm_b_addr + stage_2 * 16384, (&fc1_out_ld), kt_7 * 256, row_7, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            }
                            if (one_atom_1 != 0) {
                                tma_3d_gmem2smem_cta2(sm_sfb_addr + stage_2 * 4096, (&fc1_out_sfb1), 0, kt_7 * 4, sf_atom_1, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            } else {
                                tma_3d_gmem2smem_cta2(sm_sfb_addr + stage_2 * 4096, (&fc1_out_sfb), 0, kt_7 * 4, sf_atom_1, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            }
                            if (n_t_3 > 0) {
                                if (0 < t_boxes_1) {
                                    tma_2d_gmem2smem_cta2(sm_bt_addr + stage_2 * 4096, (&fc1_out_ld16), kt_7 * 256, t_row_1, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                                }
                                if (1 < t_boxes_1) {
                                    tma_2d_gmem2smem_cta2(sm_bt_addr + stage_2 * 4096 + 2048, (&fc1_out_ld16), kt_7 * 256, t_row_1 + 16, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                                }
                                tma_3d_gmem2smem_cta2(sm_sfbt_addr + stage_2 * 2048, (&fc1_out_sfb1), 0, kt_7 * 4, t_atom_1, ((af_addr + (stage_2) * 8) & 0xFEFFFFFF));
                            }
                        }
                        stage_2 += 1;
                        if (stage_2 == 6) { stage_2 = 0; _phase_ae_1 ^= 1; }
                    }
                }
                nit_2 = nit_2 + 1;
            }
            #pragma unroll 1
            for (int _s_1 = 0; _s_1 < 6; _s_1++) {
                mbarrier_wait(ae_addr + (stage_2) * 8, _phase_ae_1);
                stage_2 += 1;
                if (stage_2 == 6) { stage_2 = 0; _phase_ae_1 ^= 1; }
            }
        }
    }
    // ---- Role: store ----
    if (warp == 7) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // store_main
            unsigned int sst_1 = 0;
            int cta_3 = cta_rank;
            alignas(8) int pend[1];
            pend[0] = -1;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            unsigned int wst_4 = 0;
            alignas(8) int no_pend_4[1];
            int part_5 = 0;
            int _min_2_4 = ((expert_counts[0]) < (1) ? (expert_counts[0]) : (1));
            int _max_1_4 = ((expert_counts[0] + 191 >> 8) > (_min_2_4) ? (expert_counts[0] + 191 >> 8) : (_min_2_4));
            part_5 = part_5 + _max_1_4;
            int _min_4_4 = ((expert_counts[1]) < (1) ? (expert_counts[1]) : (1));
            int _max_3_4 = ((expert_counts[1] + 191 >> 8) > (_min_4_4) ? (expert_counts[1] + 191 >> 8) : (_min_4_4));
            part_5 = part_5 + _max_3_4;
            int _min_6_4 = ((expert_counts[2]) < (1) ? (expert_counts[2]) : (1));
            int _max_5_4 = ((expert_counts[2] + 191 >> 8) > (_min_6_4) ? (expert_counts[2] + 191 >> 8) : (_min_6_4));
            part_5 = part_5 + _max_5_4;
            int _min_8_4 = ((expert_counts[3]) < (1) ? (expert_counts[3]) : (1));
            int _max_7_4 = ((expert_counts[3] + 191 >> 8) > (_min_8_4) ? (expert_counts[3] + 191 >> 8) : (_min_8_4));
            part_5 = part_5 + _max_7_4;
            int _min_10_4 = ((expert_counts[4]) < (1) ? (expert_counts[4]) : (1));
            int _max_9_4 = ((expert_counts[4] + 191 >> 8) > (_min_10_4) ? (expert_counts[4] + 191 >> 8) : (_min_10_4));
            part_5 = part_5 + _max_9_4;
            int _min_12_4 = ((expert_counts[5]) < (1) ? (expert_counts[5]) : (1));
            int _max_11_4 = ((expert_counts[5] + 191 >> 8) > (_min_12_4) ? (expert_counts[5] + 191 >> 8) : (_min_12_4));
            part_5 = part_5 + _max_11_4;
            int _min_14_4 = ((expert_counts[6]) < (1) ? (expert_counts[6]) : (1));
            int _max_13_4 = ((expert_counts[6] + 191 >> 8) > (_min_14_4) ? (expert_counts[6] + 191 >> 8) : (_min_14_4));
            part_5 = part_5 + _max_13_4;
            int _min_16_4 = ((expert_counts[7]) < (1) ? (expert_counts[7]) : (1));
            int _max_15_4 = ((expert_counts[7] + 191 >> 8) > (_min_16_4) ? (expert_counts[7] + 191 >> 8) : (_min_16_4));
            part_5 = part_5 + _max_15_4;
            int _min_18_4 = ((expert_counts[8]) < (1) ? (expert_counts[8]) : (1));
            int _max_17_4 = ((expert_counts[8] + 191 >> 8) > (_min_18_4) ? (expert_counts[8] + 191 >> 8) : (_min_18_4));
            part_5 = part_5 + _max_17_4;
            int _min_20_4 = ((expert_counts[9]) < (1) ? (expert_counts[9]) : (1));
            int _max_19_4 = ((expert_counts[9] + 191 >> 8) > (_min_20_4) ? (expert_counts[9] + 191 >> 8) : (_min_20_4));
            part_5 = part_5 + _max_19_4;
            int _min_22_4 = ((expert_counts[10]) < (1) ? (expert_counts[10]) : (1));
            int _max_21_4 = ((expert_counts[10] + 191 >> 8) > (_min_22_4) ? (expert_counts[10] + 191 >> 8) : (_min_22_4));
            part_5 = part_5 + _max_21_4;
            int _min_24_4 = ((expert_counts[11]) < (1) ? (expert_counts[11]) : (1));
            int _max_23_4 = ((expert_counts[11] + 191 >> 8) > (_min_24_4) ? (expert_counts[11] + 191 >> 8) : (_min_24_4));
            part_5 = part_5 + _max_23_4;
            int total_5 = part_5 * 52;
            int lag_s_4 = 5;
            int ticket_4 = 0;
            int s_4 = 0;
            int sb_4 = 0;
            int count1_4 = expert_counts[0];
            int count2_4 = 0;
            int _min_26_4 = ((count1_4) < (1) ? (count1_4) : (1));
            int _max_25_4 = ((count1_4 + 191 >> 8) > (_min_26_4) ? (count1_4 + 191 >> 8) : (_min_26_4));
            int n1_4 = _max_25_4 * 24;
            int n2_4 = 0;
            int d1_4 = 0;
            int f1_4 = 0;
            int b1_4 = 0;
            int d2_4 = 0;
            int f2_4 = 0;
            int b2_4 = 0;
            unsigned int _phase_work_full_4 = 0;
            unsigned int _phase_sfull = 0;
            #pragma unroll 1
            for (int it_4 = 0; it_4 < total_5 + 1; it_4++) {
                if (pend[0] >= 0) {
                    uint32_t ready = mbarrier_try_wait(work_full_addr + (wst_4) * 8, _phase_work_full_4);
                    if (ready == 0) {
                        if (elect_sync()) {
                            asm volatile("cp.async.bulk.wait_group 0;");
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                            asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_done) + (pend[0]))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                        pend[0] = -1;
                    }
                }
                mbarrier_wait(work_full_addr + (wst_4) * 8, _phase_work_full_4);
                ticket_4 = (int)work_cells[wst_4 * 4];
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wst_4) * 8), "r"(1), "r"((uint32_t)(1 + (ticket_4 >> 31))) : "memory");
                wst_4 += 1;
                if (wst_4 == 4) { wst_4 = 0; _phase_work_full_4 ^= 1; }
                if (ticket_4 >= total_5) {
                    break;
                }
                while (ticket_4 >= sb_4 + n1_4 + n2_4) {
                    sb_4 = sb_4 + n1_4 + n2_4;
                    d1_4 = d1_4 + (count1_4 + 63 & -64);
                    f1_4 = f1_4 + (count1_4 + 127 & -128);
                    int _min_28_4 = ((count1_4) < (1) ? (count1_4) : (1));
                    int _max_27_4 = ((count1_4 + 191 >> 8) > (_min_28_4) ? (count1_4 + 191 >> 8) : (_min_28_4));
                    b1_4 = b1_4 + _max_27_4;
                    d2_4 = d2_4 + (count2_4 + 63 & -64);
                    f2_4 = f2_4 + (count2_4 + 127 & -128);
                    int _min_30_4 = ((count2_4) < (1) ? (count2_4) : (1));
                    int _max_29_4 = ((count2_4 + 191 >> 8) > (_min_30_4) ? (count2_4 + 191 >> 8) : (_min_30_4));
                    b2_4 = b2_4 + _max_29_4;
                    s_4 = s_4 + 1;
                    count1_4 = 0;
                    if (s_4 < 12) {
                        count1_4 = expert_counts[s_4];
                    }
                    count2_4 = 0;
                    if (s_4 >= lag_s_4) {
                        count2_4 = expert_counts[s_4 - lag_s_4];
                    }
                    int _min_32_4 = ((count1_4) < (1) ? (count1_4) : (1));
                    int _max_31_4 = ((count1_4 + 191 >> 8) > (_min_32_4) ? (count1_4 + 191 >> 8) : (_min_32_4));
                    n1_4 = _max_31_4 * 24;
                    int _min_34_4 = ((count2_4) < (1) ? (count2_4) : (1));
                    int _max_33_4 = ((count2_4 + 191 >> 8) > (_min_34_4) ? (count2_4 + 191 >> 8) : (_min_34_4));
                    n2_4 = _max_33_4 * 28;
                }
                int i_4 = ticket_4 - sb_4;
                int n_4 = n1_4 + n2_4;
                int k2_4 = i_4 * n2_4 / n_4;
                int ph_4 = (i_4 + 1) * n2_4 / n_4 - k2_4;
                int e_4 = s_4;
                int local_4 = i_4 - k2_4;
                int db_4 = d1_4;
                int fb_4 = f1_4;
                int bb_4 = b1_4;
                int cnt_4 = count1_4;
                int m_4 = 24;
                int block_4 = local_4 / m_4;
                int m_pair_4 = local_4 - block_4 * m_4;
                if (ph_4 != 0) {
                    e_4 = s_4 - lag_s_4;
                    local_4 = k2_4;
                    db_4 = d2_4;
                    fb_4 = f2_4;
                    bb_4 = b2_4;
                    cnt_4 = count2_4;
                    int _min_35_4 = ((count2_4) < (1) ? (count2_4) : (1));
                    int nb_4 = ((count2_4 + 191 >> 8) > (_min_35_4) ? (count2_4 + 191 >> 8) : (_min_35_4));
                    m_pair_4 = local_4 / nb_4;
                    block_4 = local_4 - m_pair_4 * nb_4;
                }
                int valid_4 = ((cnt_4 - block_4 * 256) < (256) ? (cnt_4 - block_4 * 256) : (256));
                int _min_37_4 = ((cnt_4) < (1) ? (cnt_4) : (1));
                int _max_36_4 = ((cnt_4 + 191 >> 8) > (_min_37_4) ? (cnt_4 + 191 >> 8) : (_min_37_4));
                if (block_4 == _max_36_4 - 1) {
                    valid_4 = cnt_4 - block_4 * 256;
                }
                if (ph_4 == 0) {
                    int m_cta_1 = m_pair_4 * 2 + cta_3;
                    int tail_1 = 0;
                    if (valid_4 > 256) {
                        tail_1 = 1;
                    }
                    #pragma unroll 1
                    for (int qq_1 = 0; qq_1 < (valid_4 + 63) / 64; qq_1++) {
                        int s0_1 = (qq_1 - tail_1) * 64;
                        if (qq_1 < tail_1) {
                            s0_1 = 256;
                        }
                        if (pend[0] >= 0) {
                            uint32_t ready_1 = mbarrier_try_wait(sfull_addr + (sst_1) * 8, _phase_sfull);
                            if (ready_1 == 0) {
                                if (elect_sync()) {
                                    asm volatile("cp.async.bulk.wait_group 0;");
                                    asm volatile("fence.proxy.async.global;" ::: "memory");
                                    asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_done) + (pend[0]))), "r"(static_cast<unsigned int>(1)) : "memory");
                                }
                                pend[0] = -1;
                            }
                        }
                        mbarrier_wait(sfull_addr + (sst_1) * 8, _phase_sfull);
                        if (elect_sync()) {
                            tma_store_2d((&fc1_out_st), m_cta_1 * 32, db_4 + block_4 * 256 + s0_1, sm_fc1_addr + sst_1 * 2048);
                            asm volatile("cp.async.bulk.commit_group;");
                            asm volatile("cp.async.bulk.wait_group.read 0;");
                            mbarrier_arrive(sempty_addr + (sst_1) * 8);
                        }
                        sst_1 += 1;
                        if (sst_1 == 4) { sst_1 = 0; _phase_sfull ^= 1; }
                    }
                    if (elect_sync()) {
                        #pragma unroll 1
                        for (int _g = valid_4 + 63 >> 6; _g < 4; _g++) {
                            asm volatile("cp.async.bulk.commit_group;");
                        }
                        if (pend[0] >= 0) {
                            asm volatile("cp.async.bulk.wait_group 4;");
                            asm volatile("fence.proxy.async.global;" ::: "memory");
                            asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_done) + (pend[0]))), "r"(static_cast<unsigned int>(1)) : "memory");
                        }
                    }
                    pend[0] = bb_4 + block_4;
                }
            }
            if (pend[0] >= 0) {
                if (elect_sync()) {
                    asm volatile("cp.async.bulk.wait_group 0;");
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_done) + (pend[0]))), "r"(static_cast<unsigned int>(1)) : "memory");
                }
                pend[0] = -1;
            }
            asm volatile("barrier.sync 4, 288;" ::: "memory");
        }
    }
    // ---- Role: d0 ----
    if (warp == 8) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // d0_main
            int pk = 0;
            unsigned int stage_addr = sm_pull_addr + 0;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            int meta_launch = metadata_ready[0];
            int meta_copy = meta_launch & 1;
            if (lane < mega_pg_world) {
                {
                    int _poll_v_1;
                    do {
                        asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(_poll_v_1) : "l"((reinterpret_cast<int*>(x_ready) + (lane))) : "memory");
                    } while (_poll_v_1 < static_cast<int>(meta_launch + 1));
                }
            }
            __syncwarp();
            int gw = bid * 4;
            int gcount = num_bids * 4;
            int rows = 0;
            rows = rows + expert_counts[0];
            rows = rows + expert_counts[1];
            rows = rows + expert_counts[2];
            rows = rows + expert_counts[3];
            rows = rows + expert_counts[4];
            rows = rows + expert_counts[5];
            rows = rows + expert_counts[6];
            rows = rows + expert_counts[7];
            rows = rows + expert_counts[8];
            rows = rows + expert_counts[9];
            rows = rows + expert_counts[10];
            rows = rows + expert_counts[11];
            int nrows = 0;
            if (gw < rows) {
                nrows = (rows - gw + gcount - 1) / gcount;
            }
            int e_5 = 0;
            int begin = 0;
            int end = expert_counts[0];
            int sf_begin = 0;
            int block_begin = 0;
            int pw = 0;
            alignas(8) int slot_pool[2];
            alignas(8) int slot_sf[2];
            alignas(8) int slot_block[2];
            #pragma unroll 1
            for (int k = 0; k < nrows; k++) {
                int cur_pool = 0;
                int cur_sf = 0;
                int cur_block = 0;
                if (k < nrows) {
                    int d = gw + k * gcount;
                    while (d >= end) {
                        int count_e = expert_counts[e_5];
                        sf_begin = sf_begin + (count_e + 127 & -128);
                        int _min_3 = ((count_e) < (1) ? (count_e) : (1));
                        int _max_2 = ((count_e + 191 >> 8) > (_min_3) ? (count_e + 191 >> 8) : (_min_3));
                        block_begin = block_begin + _max_2;
                        begin = end;
                        e_5 = e_5 + 1;
                        end = end + expert_counts[e_5];
                    }
                    int t_2 = d - begin;
                    cur_pool = pool_expert_base[e_5] + t_2;
                    cur_sf = sf_begin + t_2;
                    int _min_6_5 = ((end - begin) < (1) ? (end - begin) : (1));
                    int _max_5_5 = ((end - begin + 191 >> 8) > (_min_6_5) ? (end - begin + 191 >> 8) : (_min_6_5));
                    int _min_4_5 = ((t_2 >> 8) < (_max_5_5 - 1) ? (t_2 >> 8) : (_max_5_5 - 1));
                    cur_block = block_begin + _min_4_5;
                    uint32_t both[2];
                    do {
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both[0]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool >> 4 << 5) + (meta_copy << 4) + (cur_pool & 15)))) : "memory");
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both[1]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool >> 4 << 5) + (meta_copy << 4) + (cur_pool & 15))) + 1) : "memory");
                    } while (
                        (both[0] == 0x80000000u) || (both[1] == 0x80000000u)
                    );
                    long long record = (long long)(unsigned int)both[0];
                    if (elect_sync()) {
                        fc1_topk_scores[cur_pool] = __uint_as_float((unsigned int)both[1]);
                    }
                    int lo_0 = (int)(record & 4294967295ll);
                    int src_token = lo_0 & 65535;
                    int src_rank = cake_floor_mod<int>(lo_0 >> 24 & 255, mega_pg_world);
                    int ks = k % 2;
                    if (ks == 0) {
                        slot_pool[0] = cur_pool;
                        slot_sf[0] = cur_sf;
                        slot_block[0] = cur_block;
                    }
                    if (ks == 1) {
                        slot_pool[1] = cur_pool;
                        slot_sf[1] = cur_sf;
                        slot_block[1] = cur_block;
                    }
                    unsigned int slot = stage_addr + (unsigned int)(ks * 4032);
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive_expect_tx(pull_0_addr + ((int)((unsigned int)pk % 2)) * 8, 4032);
                        cp_async_bulk_gmem2smem(slot, reinterpret_cast<uint8_t*>(activation_peers.ptrs[src_rank]) + (unsigned long long)((unsigned long long)src_token * 3584ull), 3584, pull_0_addr + ((int)((unsigned int)pk % 2)) * 8);
                        cp_async_bulk_gmem2smem(slot + 3584, reinterpret_cast<uint8_t*>(activation_sf_peers.ptrs[src_rank]) + (unsigned long long)((unsigned long long)src_token * 448ull), 448, pull_0_addr + ((int)((unsigned int)pk % 2)) * 8);
                    }
                    pk += 1;
                }
                if (k >= 0) {
                    int _stage_pull_0 = (int)((unsigned int)pw % 2);
                    int _parity_pull_0 = (int)((unsigned int)pw / 2 % 2);
                    mbarrier_wait(pull_0_addr + (_stage_pull_0) * 8, _parity_pull_0);
                    pw += 1;
                    int ps = k % 2;
                    int prev_pool = slot_pool[0];
                    int prev_sf = slot_sf[0];
                    int prev_block = slot_block[0];
                    if (ps == 1) {
                        prev_pool = slot_pool[1];
                        prev_sf = slot_sf[1];
                        prev_block = slot_block[1];
                    }
                    unsigned int pslot = stage_addr + (unsigned int)(ps * 4032);
                    if (elect_sync()) {
                        {
                            void* _cpbulk_dst_7 = reinterpret_cast<void*>(pool_data + (unsigned long long)((unsigned long long)prev_pool * 3584ull));
                            asm volatile(
                                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                :: "l"(_cpbulk_dst_7), "r"(pslot), "r"((uint32_t)(3584))
                                : "memory");
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    int w_0 = lane;
                    if (w_0 < 112) {
                        alignas(8) unsigned int word_0[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_0[0])) : "r"(pslot + (unsigned int)(3584 + w_0 * 4)));
                        int sf_offset_2 = ((prev_sf >> 7) * 112 + w_0) * 512 + (prev_sf & 31) * 16 + (prev_sf >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_2)[0] = word_0[0];
                    }
                    int w_1 = 32 + lane;
                    if (w_1 < 112) {
                        alignas(8) unsigned int word_1[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_1[0])) : "r"(pslot + (unsigned int)(3584 + w_1 * 4)));
                        int sf_offset_3 = ((prev_sf >> 7) * 112 + w_1) * 512 + (prev_sf & 31) * 16 + (prev_sf >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_3)[0] = word_1[0];
                    }
                    int w_2 = 64 + lane;
                    if (w_2 < 112) {
                        alignas(8) unsigned int word_2[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_2[0])) : "r"(pslot + (unsigned int)(3584 + w_2 * 4)));
                        int sf_offset_4 = ((prev_sf >> 7) * 112 + w_2) * 512 + (prev_sf & 31) * 16 + (prev_sf >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_4)[0] = word_2[0];
                    }
                    int w_3 = 96 + lane;
                    if (w_3 < 112) {
                        alignas(8) unsigned int word_3[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_3[0])) : "r"(pslot + (unsigned int)(3584 + w_3 * 4)));
                        int sf_offset_5 = ((prev_sf >> 7) * 112 + w_3) * 512 + (prev_sf & 31) * 16 + (prev_sf >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_5)[0] = word_3[0];
                    }
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group 0;");
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_ready) + (prev_block))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            int stale_rows = metadata_ready[1 + (meta_copy ^ 1)];
            #pragma unroll 1
            for (int r = gw * 32 + lane; r < stale_rows; r += gcount * 32) {
                token_src_metadata[(r >> 4 << 5) + ((meta_copy ^ 1) << 4) + (r & 15)] = -9223372034707292160ll;
            }
            asm volatile("barrier.sync 4, 288;" ::: "memory");
            if (elect_sync()) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(sync_words)), "r"(static_cast<unsigned int>(1)) : "memory");
            }
            if (bid == 0) {
                if (elect_sync()) {
                    {
                    unsigned int _acquire_observed;
                    do {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(_acquire_observed) : "l"((reinterpret_cast<unsigned int*>(sync_words) + (0))) : "memory");
                    } while (static_cast<unsigned int>(_acquire_observed - static_cast<unsigned int>((unsigned int)num_ctas)) >= static_cast<unsigned int>(2147483648u));
                    }
                }
                __syncwarp();
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                int signal = 1;
                if (signal != 0) {
                    if (elect_sync()) {
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        asm volatile("fence.acq_rel.sys;" ::: "memory");
                        #pragma unroll 1
                        for (int peer = 0; peer < mega_pg_world; peer++) {
                            asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(tail_ready_peers.ptrs[peer])) + (mega_pg_rank))), "r"(static_cast<unsigned int>((unsigned int)(meta_launch + 1))) : "memory");
                        }
                    }
                    __syncwarp();
                }
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int t0 = lane;
                #pragma unroll 1
                for (int i_5 = t0; i_5 < block_words; i_5 += 128) {
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_ready)) + (i_5))), "r"(static_cast<unsigned int>(0)) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_done)) + (i_5))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_6 = t0; i_6 < e_pad; i_6 += 128) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sizes)) + (i_6))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_7 = t0; i_7 < size_counter_words; i_7 += 128) {
                    router_size_counter[i_7] = 0;
                }
                if (t0 == 0) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready))), "r"(static_cast<unsigned int>((unsigned int)(meta_launch + 1))) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready)) + (1 + meta_copy))), "r"(static_cast<unsigned int>((unsigned int)(pool_expert_base[11] + expert_counts[11]))) : "memory");
                }
                if (elect_sync()) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sizes_ready))), "r"(static_cast<unsigned int>(0)) : "memory");
                    sorted_metadata_ready[0] = 0;
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(push_table_ready))), "r"(static_cast<unsigned int>(0)) : "memory");
                    router_histogram_done[0] = 0;
                    source_base_ready[0] = 0;
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sync_words)) + (0))), "r"(static_cast<unsigned int>(0)) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sync_words)) + (1))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                __syncwarp();
                if (lane < mega_pg_world) {
                    {
                        int _poll_v_8;
                        do {
                            asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(_poll_v_8) : "l"((reinterpret_cast<int*>(tail_ready) + (lane))) : "memory");
                        } while (_poll_v_8 < static_cast<int>(meta_launch + 1));
                    }
                }
                __syncwarp();
            }
        }
    }
    // ---- Role: d1 ----
    if (warp == 9) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // d1_main
            int pk_1 = 0;
            unsigned int stage_addr_1 = sm_pull_addr + 8064;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            int meta_launch_1 = metadata_ready[0];
            int meta_copy_1 = meta_launch_1 & 1;
            if (lane < mega_pg_world) {
                {
                    int _poll_v_1;
                    do {
                        asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(_poll_v_1) : "l"((reinterpret_cast<int*>(x_ready) + (lane))) : "memory");
                    } while (_poll_v_1 < static_cast<int>(meta_launch_1 + 1));
                }
            }
            __syncwarp();
            int gw_1 = bid * 4 + 1;
            int gcount_1 = num_bids * 4;
            int rows_1 = 0;
            rows_1 = rows_1 + expert_counts[0];
            rows_1 = rows_1 + expert_counts[1];
            rows_1 = rows_1 + expert_counts[2];
            rows_1 = rows_1 + expert_counts[3];
            rows_1 = rows_1 + expert_counts[4];
            rows_1 = rows_1 + expert_counts[5];
            rows_1 = rows_1 + expert_counts[6];
            rows_1 = rows_1 + expert_counts[7];
            rows_1 = rows_1 + expert_counts[8];
            rows_1 = rows_1 + expert_counts[9];
            rows_1 = rows_1 + expert_counts[10];
            rows_1 = rows_1 + expert_counts[11];
            int nrows_1 = 0;
            if (gw_1 < rows_1) {
                nrows_1 = (rows_1 - gw_1 + gcount_1 - 1) / gcount_1;
            }
            int e_6 = 0;
            int begin_1 = 0;
            int end_1 = expert_counts[0];
            int sf_begin_1 = 0;
            int block_begin_1 = 0;
            int pw_1 = 0;
            alignas(8) int slot_pool_1[2];
            alignas(8) int slot_sf_1[2];
            alignas(8) int slot_block_1[2];
            #pragma unroll 1
            for (int k_1 = 0; k_1 < nrows_1; k_1++) {
                int cur_pool_1 = 0;
                int cur_sf_1 = 0;
                int cur_block_1 = 0;
                if (k_1 < nrows_1) {
                    int d_1 = gw_1 + k_1 * gcount_1;
                    while (d_1 >= end_1) {
                        int count_e_1 = expert_counts[e_6];
                        sf_begin_1 = sf_begin_1 + (count_e_1 + 127 & -128);
                        int _min_3_1 = ((count_e_1) < (1) ? (count_e_1) : (1));
                        int _max_2_1 = ((count_e_1 + 191 >> 8) > (_min_3_1) ? (count_e_1 + 191 >> 8) : (_min_3_1));
                        block_begin_1 = block_begin_1 + _max_2_1;
                        begin_1 = end_1;
                        e_6 = e_6 + 1;
                        end_1 = end_1 + expert_counts[e_6];
                    }
                    int t_3 = d_1 - begin_1;
                    cur_pool_1 = pool_expert_base[e_6] + t_3;
                    cur_sf_1 = sf_begin_1 + t_3;
                    int _min_6_6 = ((end_1 - begin_1) < (1) ? (end_1 - begin_1) : (1));
                    int _max_5_6 = ((end_1 - begin_1 + 191 >> 8) > (_min_6_6) ? (end_1 - begin_1 + 191 >> 8) : (_min_6_6));
                    int _min_4_6 = ((t_3 >> 8) < (_max_5_6 - 1) ? (t_3 >> 8) : (_max_5_6 - 1));
                    cur_block_1 = block_begin_1 + _min_4_6;
                    uint32_t both_1[2];
                    do {
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both_1[0]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool_1 >> 4 << 5) + (meta_copy_1 << 4) + (cur_pool_1 & 15)))) : "memory");
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both_1[1]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool_1 >> 4 << 5) + (meta_copy_1 << 4) + (cur_pool_1 & 15))) + 1) : "memory");
                    } while (
                        (both_1[0] == 0x80000000u) || (both_1[1] == 0x80000000u)
                    );
                    long long record_1 = (long long)(unsigned int)both_1[0];
                    if (elect_sync()) {
                        fc1_topk_scores[cur_pool_1] = __uint_as_float((unsigned int)both_1[1]);
                    }
                    int lo_1 = (int)(record_1 & 4294967295ll);
                    int src_token_1 = lo_1 & 65535;
                    int src_rank_1 = cake_floor_mod<int>(lo_1 >> 24 & 255, mega_pg_world);
                    int ks_1 = k_1 % 2;
                    if (ks_1 == 0) {
                        slot_pool_1[0] = cur_pool_1;
                        slot_sf_1[0] = cur_sf_1;
                        slot_block_1[0] = cur_block_1;
                    }
                    if (ks_1 == 1) {
                        slot_pool_1[1] = cur_pool_1;
                        slot_sf_1[1] = cur_sf_1;
                        slot_block_1[1] = cur_block_1;
                    }
                    unsigned int slot_1 = stage_addr_1 + (unsigned int)(ks_1 * 4032);
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive_expect_tx(pull_1_addr + ((int)((unsigned int)pk_1 % 2)) * 8, 4032);
                        cp_async_bulk_gmem2smem(slot_1, reinterpret_cast<uint8_t*>(activation_peers.ptrs[src_rank_1]) + (unsigned long long)((unsigned long long)src_token_1 * 3584ull), 3584, pull_1_addr + ((int)((unsigned int)pk_1 % 2)) * 8);
                        cp_async_bulk_gmem2smem(slot_1 + 3584, reinterpret_cast<uint8_t*>(activation_sf_peers.ptrs[src_rank_1]) + (unsigned long long)((unsigned long long)src_token_1 * 448ull), 448, pull_1_addr + ((int)((unsigned int)pk_1 % 2)) * 8);
                    }
                    pk_1 += 1;
                }
                if (k_1 >= 0) {
                    int _stage_pull_1 = (int)((unsigned int)pw_1 % 2);
                    int _parity_pull_1 = (int)((unsigned int)pw_1 / 2 % 2);
                    mbarrier_wait(pull_1_addr + (_stage_pull_1) * 8, _parity_pull_1);
                    pw_1 += 1;
                    int ps_1 = k_1 % 2;
                    int prev_pool_1 = slot_pool_1[0];
                    int prev_sf_1 = slot_sf_1[0];
                    int prev_block_1 = slot_block_1[0];
                    if (ps_1 == 1) {
                        prev_pool_1 = slot_pool_1[1];
                        prev_sf_1 = slot_sf_1[1];
                        prev_block_1 = slot_block_1[1];
                    }
                    unsigned int pslot_1 = stage_addr_1 + (unsigned int)(ps_1 * 4032);
                    if (elect_sync()) {
                        {
                            void* _cpbulk_dst_7 = reinterpret_cast<void*>(pool_data + (unsigned long long)((unsigned long long)prev_pool_1 * 3584ull));
                            asm volatile(
                                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                :: "l"(_cpbulk_dst_7), "r"(pslot_1), "r"((uint32_t)(3584))
                                : "memory");
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    int w_4 = lane;
                    if (w_4 < 112) {
                        alignas(8) unsigned int word_4[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_4[0])) : "r"(pslot_1 + (unsigned int)(3584 + w_4 * 4)));
                        int sf_offset_6 = ((prev_sf_1 >> 7) * 112 + w_4) * 512 + (prev_sf_1 & 31) * 16 + (prev_sf_1 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_6)[0] = word_4[0];
                    }
                    int w_5 = 32 + lane;
                    if (w_5 < 112) {
                        alignas(8) unsigned int word_5[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_5[0])) : "r"(pslot_1 + (unsigned int)(3584 + w_5 * 4)));
                        int sf_offset_7 = ((prev_sf_1 >> 7) * 112 + w_5) * 512 + (prev_sf_1 & 31) * 16 + (prev_sf_1 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_7)[0] = word_5[0];
                    }
                    int w_6 = 64 + lane;
                    if (w_6 < 112) {
                        alignas(8) unsigned int word_6[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_6[0])) : "r"(pslot_1 + (unsigned int)(3584 + w_6 * 4)));
                        int sf_offset_8 = ((prev_sf_1 >> 7) * 112 + w_6) * 512 + (prev_sf_1 & 31) * 16 + (prev_sf_1 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_8)[0] = word_6[0];
                    }
                    int w_7 = 96 + lane;
                    if (w_7 < 112) {
                        alignas(8) unsigned int word_7[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_7[0])) : "r"(pslot_1 + (unsigned int)(3584 + w_7 * 4)));
                        int sf_offset_9 = ((prev_sf_1 >> 7) * 112 + w_7) * 512 + (prev_sf_1 & 31) * 16 + (prev_sf_1 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_9)[0] = word_7[0];
                    }
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group 0;");
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_ready) + (prev_block_1))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            int stale_rows_1 = metadata_ready[1 + (meta_copy_1 ^ 1)];
            #pragma unroll 1
            for (int r_1 = gw_1 * 32 + lane; r_1 < stale_rows_1; r_1 += gcount_1 * 32) {
                token_src_metadata[(r_1 >> 4 << 5) + ((meta_copy_1 ^ 1) << 4) + (r_1 & 15)] = -9223372034707292160ll;
            }
            asm volatile("barrier.sync 4, 288;" ::: "memory");
            if (bid == 0) {
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int t0_1 = 32 + lane;
                #pragma unroll 1
                for (int i_8 = t0_1; i_8 < block_words; i_8 += 128) {
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_ready)) + (i_8))), "r"(static_cast<unsigned int>(0)) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_done)) + (i_8))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_9 = t0_1; i_9 < e_pad; i_9 += 128) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sizes)) + (i_9))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_10 = t0_1; i_10 < size_counter_words; i_10 += 128) {
                    router_size_counter[i_10] = 0;
                }
                if (t0_1 == 0) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready))), "r"(static_cast<unsigned int>((unsigned int)(meta_launch_1 + 1))) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready)) + (1 + meta_copy_1))), "r"(static_cast<unsigned int>((unsigned int)(pool_expert_base[11] + expert_counts[11]))) : "memory");
                }
                asm volatile("barrier.sync 3, 128;" ::: "memory");
            }
        }
    }
    // ---- Role: d2 ----
    if (warp == 10) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // d2_main
            int pk_2 = 0;
            unsigned int stage_addr_2 = sm_pull_addr + 16128;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            int meta_launch_2 = metadata_ready[0];
            int meta_copy_2 = meta_launch_2 & 1;
            if (lane < mega_pg_world) {
                {
                    int _poll_v_1;
                    do {
                        asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(_poll_v_1) : "l"((reinterpret_cast<int*>(x_ready) + (lane))) : "memory");
                    } while (_poll_v_1 < static_cast<int>(meta_launch_2 + 1));
                }
            }
            __syncwarp();
            int gw_2 = bid * 4 + 2;
            int gcount_2 = num_bids * 4;
            int rows_2 = 0;
            rows_2 = rows_2 + expert_counts[0];
            rows_2 = rows_2 + expert_counts[1];
            rows_2 = rows_2 + expert_counts[2];
            rows_2 = rows_2 + expert_counts[3];
            rows_2 = rows_2 + expert_counts[4];
            rows_2 = rows_2 + expert_counts[5];
            rows_2 = rows_2 + expert_counts[6];
            rows_2 = rows_2 + expert_counts[7];
            rows_2 = rows_2 + expert_counts[8];
            rows_2 = rows_2 + expert_counts[9];
            rows_2 = rows_2 + expert_counts[10];
            rows_2 = rows_2 + expert_counts[11];
            int nrows_2 = 0;
            if (gw_2 < rows_2) {
                nrows_2 = (rows_2 - gw_2 + gcount_2 - 1) / gcount_2;
            }
            int e_7 = 0;
            int begin_2 = 0;
            int end_2 = expert_counts[0];
            int sf_begin_2 = 0;
            int block_begin_2 = 0;
            int pw_2 = 0;
            alignas(8) int slot_pool_2[2];
            alignas(8) int slot_sf_2[2];
            alignas(8) int slot_block_2[2];
            #pragma unroll 1
            for (int k_2 = 0; k_2 < nrows_2; k_2++) {
                int cur_pool_2 = 0;
                int cur_sf_2 = 0;
                int cur_block_2 = 0;
                if (k_2 < nrows_2) {
                    int d_2 = gw_2 + k_2 * gcount_2;
                    while (d_2 >= end_2) {
                        int count_e_2 = expert_counts[e_7];
                        sf_begin_2 = sf_begin_2 + (count_e_2 + 127 & -128);
                        int _min_3_2 = ((count_e_2) < (1) ? (count_e_2) : (1));
                        int _max_2_2 = ((count_e_2 + 191 >> 8) > (_min_3_2) ? (count_e_2 + 191 >> 8) : (_min_3_2));
                        block_begin_2 = block_begin_2 + _max_2_2;
                        begin_2 = end_2;
                        e_7 = e_7 + 1;
                        end_2 = end_2 + expert_counts[e_7];
                    }
                    int t_4 = d_2 - begin_2;
                    cur_pool_2 = pool_expert_base[e_7] + t_4;
                    cur_sf_2 = sf_begin_2 + t_4;
                    int _min_6_7 = ((end_2 - begin_2) < (1) ? (end_2 - begin_2) : (1));
                    int _max_5_7 = ((end_2 - begin_2 + 191 >> 8) > (_min_6_7) ? (end_2 - begin_2 + 191 >> 8) : (_min_6_7));
                    int _min_4_7 = ((t_4 >> 8) < (_max_5_7 - 1) ? (t_4 >> 8) : (_max_5_7 - 1));
                    cur_block_2 = block_begin_2 + _min_4_7;
                    uint32_t both_2[2];
                    do {
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both_2[0]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool_2 >> 4 << 5) + (meta_copy_2 << 4) + (cur_pool_2 & 15)))) : "memory");
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both_2[1]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool_2 >> 4 << 5) + (meta_copy_2 << 4) + (cur_pool_2 & 15))) + 1) : "memory");
                    } while (
                        (both_2[0] == 0x80000000u) || (both_2[1] == 0x80000000u)
                    );
                    long long record_2 = (long long)(unsigned int)both_2[0];
                    if (elect_sync()) {
                        fc1_topk_scores[cur_pool_2] = __uint_as_float((unsigned int)both_2[1]);
                    }
                    int lo_2 = (int)(record_2 & 4294967295ll);
                    int src_token_2 = lo_2 & 65535;
                    int src_rank_2 = cake_floor_mod<int>(lo_2 >> 24 & 255, mega_pg_world);
                    int ks_2 = k_2 % 2;
                    if (ks_2 == 0) {
                        slot_pool_2[0] = cur_pool_2;
                        slot_sf_2[0] = cur_sf_2;
                        slot_block_2[0] = cur_block_2;
                    }
                    if (ks_2 == 1) {
                        slot_pool_2[1] = cur_pool_2;
                        slot_sf_2[1] = cur_sf_2;
                        slot_block_2[1] = cur_block_2;
                    }
                    unsigned int slot_2 = stage_addr_2 + (unsigned int)(ks_2 * 4032);
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive_expect_tx(pull_2_addr + ((int)((unsigned int)pk_2 % 2)) * 8, 4032);
                        cp_async_bulk_gmem2smem(slot_2, reinterpret_cast<uint8_t*>(activation_peers.ptrs[src_rank_2]) + (unsigned long long)((unsigned long long)src_token_2 * 3584ull), 3584, pull_2_addr + ((int)((unsigned int)pk_2 % 2)) * 8);
                        cp_async_bulk_gmem2smem(slot_2 + 3584, reinterpret_cast<uint8_t*>(activation_sf_peers.ptrs[src_rank_2]) + (unsigned long long)((unsigned long long)src_token_2 * 448ull), 448, pull_2_addr + ((int)((unsigned int)pk_2 % 2)) * 8);
                    }
                    pk_2 += 1;
                }
                if (k_2 >= 0) {
                    int _stage_pull_2 = (int)((unsigned int)pw_2 % 2);
                    int _parity_pull_2 = (int)((unsigned int)pw_2 / 2 % 2);
                    mbarrier_wait(pull_2_addr + (_stage_pull_2) * 8, _parity_pull_2);
                    pw_2 += 1;
                    int ps_2 = k_2 % 2;
                    int prev_pool_2 = slot_pool_2[0];
                    int prev_sf_2 = slot_sf_2[0];
                    int prev_block_2 = slot_block_2[0];
                    if (ps_2 == 1) {
                        prev_pool_2 = slot_pool_2[1];
                        prev_sf_2 = slot_sf_2[1];
                        prev_block_2 = slot_block_2[1];
                    }
                    unsigned int pslot_2 = stage_addr_2 + (unsigned int)(ps_2 * 4032);
                    if (elect_sync()) {
                        {
                            void* _cpbulk_dst_7 = reinterpret_cast<void*>(pool_data + (unsigned long long)((unsigned long long)prev_pool_2 * 3584ull));
                            asm volatile(
                                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                :: "l"(_cpbulk_dst_7), "r"(pslot_2), "r"((uint32_t)(3584))
                                : "memory");
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    int w_8 = lane;
                    if (w_8 < 112) {
                        alignas(8) unsigned int word_8[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_8[0])) : "r"(pslot_2 + (unsigned int)(3584 + w_8 * 4)));
                        int sf_offset_10 = ((prev_sf_2 >> 7) * 112 + w_8) * 512 + (prev_sf_2 & 31) * 16 + (prev_sf_2 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_10)[0] = word_8[0];
                    }
                    int w_9 = 32 + lane;
                    if (w_9 < 112) {
                        alignas(8) unsigned int word_9[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_9[0])) : "r"(pslot_2 + (unsigned int)(3584 + w_9 * 4)));
                        int sf_offset_11 = ((prev_sf_2 >> 7) * 112 + w_9) * 512 + (prev_sf_2 & 31) * 16 + (prev_sf_2 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_11)[0] = word_9[0];
                    }
                    int w_10 = 64 + lane;
                    if (w_10 < 112) {
                        alignas(8) unsigned int word_10[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_10[0])) : "r"(pslot_2 + (unsigned int)(3584 + w_10 * 4)));
                        int sf_offset_12 = ((prev_sf_2 >> 7) * 112 + w_10) * 512 + (prev_sf_2 & 31) * 16 + (prev_sf_2 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_12)[0] = word_10[0];
                    }
                    int w_11 = 96 + lane;
                    if (w_11 < 112) {
                        alignas(8) unsigned int word_11[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_11[0])) : "r"(pslot_2 + (unsigned int)(3584 + w_11 * 4)));
                        int sf_offset_13 = ((prev_sf_2 >> 7) * 112 + w_11) * 512 + (prev_sf_2 & 31) * 16 + (prev_sf_2 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_13)[0] = word_11[0];
                    }
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group 0;");
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_ready) + (prev_block_2))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            int stale_rows_2 = metadata_ready[1 + (meta_copy_2 ^ 1)];
            #pragma unroll 1
            for (int r_2 = gw_2 * 32 + lane; r_2 < stale_rows_2; r_2 += gcount_2 * 32) {
                token_src_metadata[(r_2 >> 4 << 5) + ((meta_copy_2 ^ 1) << 4) + (r_2 & 15)] = -9223372034707292160ll;
            }
            asm volatile("barrier.sync 4, 288;" ::: "memory");
            if (bid == 0) {
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int t0_2 = 64 + lane;
                #pragma unroll 1
                for (int i_11 = t0_2; i_11 < block_words; i_11 += 128) {
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_ready)) + (i_11))), "r"(static_cast<unsigned int>(0)) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_done)) + (i_11))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_12 = t0_2; i_12 < e_pad; i_12 += 128) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sizes)) + (i_12))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_13 = t0_2; i_13 < size_counter_words; i_13 += 128) {
                    router_size_counter[i_13] = 0;
                }
                if (t0_2 == 0) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready))), "r"(static_cast<unsigned int>((unsigned int)(meta_launch_2 + 1))) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready)) + (1 + meta_copy_2))), "r"(static_cast<unsigned int>((unsigned int)(pool_expert_base[11] + expert_counts[11]))) : "memory");
                }
                asm volatile("barrier.sync 3, 128;" ::: "memory");
            }
        }
    }
    // ---- Role: d3 ----
    if (warp == 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // d3_main
            int pk_3 = 0;
            unsigned int stage_addr_3 = sm_pull_addr + 24192;
            {
                int _poll_v_0;
                do {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(_poll_v_0) : "l"(reinterpret_cast<int*>(push_table_ready)) : "memory");
                } while (_poll_v_0 < static_cast<int>(1));
            }
            int meta_launch_3 = metadata_ready[0];
            int meta_copy_3 = meta_launch_3 & 1;
            if (lane < mega_pg_world) {
                {
                    int _poll_v_1;
                    do {
                        asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(_poll_v_1) : "l"((reinterpret_cast<int*>(x_ready) + (lane))) : "memory");
                    } while (_poll_v_1 < static_cast<int>(meta_launch_3 + 1));
                }
            }
            __syncwarp();
            int gw_3 = bid * 4 + 3;
            int gcount_3 = num_bids * 4;
            int rows_3 = 0;
            rows_3 = rows_3 + expert_counts[0];
            rows_3 = rows_3 + expert_counts[1];
            rows_3 = rows_3 + expert_counts[2];
            rows_3 = rows_3 + expert_counts[3];
            rows_3 = rows_3 + expert_counts[4];
            rows_3 = rows_3 + expert_counts[5];
            rows_3 = rows_3 + expert_counts[6];
            rows_3 = rows_3 + expert_counts[7];
            rows_3 = rows_3 + expert_counts[8];
            rows_3 = rows_3 + expert_counts[9];
            rows_3 = rows_3 + expert_counts[10];
            rows_3 = rows_3 + expert_counts[11];
            int nrows_3 = 0;
            if (gw_3 < rows_3) {
                nrows_3 = (rows_3 - gw_3 + gcount_3 - 1) / gcount_3;
            }
            int e_8 = 0;
            int begin_3 = 0;
            int end_3 = expert_counts[0];
            int sf_begin_3 = 0;
            int block_begin_3 = 0;
            int pw_3 = 0;
            alignas(8) int slot_pool_3[2];
            alignas(8) int slot_sf_3[2];
            alignas(8) int slot_block_3[2];
            #pragma unroll 1
            for (int k_3 = 0; k_3 < nrows_3; k_3++) {
                int cur_pool_3 = 0;
                int cur_sf_3 = 0;
                int cur_block_3 = 0;
                if (k_3 < nrows_3) {
                    int d_3 = gw_3 + k_3 * gcount_3;
                    while (d_3 >= end_3) {
                        int count_e_3 = expert_counts[e_8];
                        sf_begin_3 = sf_begin_3 + (count_e_3 + 127 & -128);
                        int _min_3_3 = ((count_e_3) < (1) ? (count_e_3) : (1));
                        int _max_2_3 = ((count_e_3 + 191 >> 8) > (_min_3_3) ? (count_e_3 + 191 >> 8) : (_min_3_3));
                        block_begin_3 = block_begin_3 + _max_2_3;
                        begin_3 = end_3;
                        e_8 = e_8 + 1;
                        end_3 = end_3 + expert_counts[e_8];
                    }
                    int t_5 = d_3 - begin_3;
                    cur_pool_3 = pool_expert_base[e_8] + t_5;
                    cur_sf_3 = sf_begin_3 + t_5;
                    int _min_6_8 = ((end_3 - begin_3) < (1) ? (end_3 - begin_3) : (1));
                    int _max_5_8 = ((end_3 - begin_3 + 191 >> 8) > (_min_6_8) ? (end_3 - begin_3 + 191 >> 8) : (_min_6_8));
                    int _min_4_8 = ((t_5 >> 8) < (_max_5_8 - 1) ? (t_5 >> 8) : (_max_5_8 - 1));
                    cur_block_3 = block_begin_3 + _min_4_8;
                    uint32_t both_3[2];
                    do {
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both_3[0]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool_3 >> 4 << 5) + (meta_copy_3 << 4) + (cur_pool_3 & 15)))) : "memory");
                        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(both_3[1]) : "l"(reinterpret_cast<unsigned int*>(token_src_metadata + ((cur_pool_3 >> 4 << 5) + (meta_copy_3 << 4) + (cur_pool_3 & 15))) + 1) : "memory");
                    } while (
                        (both_3[0] == 0x80000000u) || (both_3[1] == 0x80000000u)
                    );
                    long long record_3 = (long long)(unsigned int)both_3[0];
                    if (elect_sync()) {
                        fc1_topk_scores[cur_pool_3] = __uint_as_float((unsigned int)both_3[1]);
                    }
                    int lo_3 = (int)(record_3 & 4294967295ll);
                    int src_token_3 = lo_3 & 65535;
                    int src_rank_3 = cake_floor_mod<int>(lo_3 >> 24 & 255, mega_pg_world);
                    int ks_3 = k_3 % 2;
                    if (ks_3 == 0) {
                        slot_pool_3[0] = cur_pool_3;
                        slot_sf_3[0] = cur_sf_3;
                        slot_block_3[0] = cur_block_3;
                    }
                    if (ks_3 == 1) {
                        slot_pool_3[1] = cur_pool_3;
                        slot_sf_3[1] = cur_sf_3;
                        slot_block_3[1] = cur_block_3;
                    }
                    unsigned int slot_3 = stage_addr_3 + (unsigned int)(ks_3 * 4032);
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive_expect_tx(pull_3_addr + ((int)((unsigned int)pk_3 % 2)) * 8, 4032);
                        cp_async_bulk_gmem2smem(slot_3, reinterpret_cast<uint8_t*>(activation_peers.ptrs[src_rank_3]) + (unsigned long long)((unsigned long long)src_token_3 * 3584ull), 3584, pull_3_addr + ((int)((unsigned int)pk_3 % 2)) * 8);
                        cp_async_bulk_gmem2smem(slot_3 + 3584, reinterpret_cast<uint8_t*>(activation_sf_peers.ptrs[src_rank_3]) + (unsigned long long)((unsigned long long)src_token_3 * 448ull), 448, pull_3_addr + ((int)((unsigned int)pk_3 % 2)) * 8);
                    }
                    pk_3 += 1;
                }
                if (k_3 >= 0) {
                    int _stage_pull_3 = (int)((unsigned int)pw_3 % 2);
                    int _parity_pull_3 = (int)((unsigned int)pw_3 / 2 % 2);
                    mbarrier_wait(pull_3_addr + (_stage_pull_3) * 8, _parity_pull_3);
                    pw_3 += 1;
                    int ps_3 = k_3 % 2;
                    int prev_pool_3 = slot_pool_3[0];
                    int prev_sf_3 = slot_sf_3[0];
                    int prev_block_3 = slot_block_3[0];
                    if (ps_3 == 1) {
                        prev_pool_3 = slot_pool_3[1];
                        prev_sf_3 = slot_sf_3[1];
                        prev_block_3 = slot_block_3[1];
                    }
                    unsigned int pslot_3 = stage_addr_3 + (unsigned int)(ps_3 * 4032);
                    if (elect_sync()) {
                        {
                            void* _cpbulk_dst_7 = reinterpret_cast<void*>(pool_data + (unsigned long long)((unsigned long long)prev_pool_3 * 3584ull));
                            asm volatile(
                                "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                :: "l"(_cpbulk_dst_7), "r"(pslot_3), "r"((uint32_t)(3584))
                                : "memory");
                        }
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    int w_12 = lane;
                    if (w_12 < 112) {
                        alignas(8) unsigned int word_12[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_12[0])) : "r"(pslot_3 + (unsigned int)(3584 + w_12 * 4)));
                        int sf_offset_14 = ((prev_sf_3 >> 7) * 112 + w_12) * 512 + (prev_sf_3 & 31) * 16 + (prev_sf_3 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_14)[0] = word_12[0];
                    }
                    int w_13 = 32 + lane;
                    if (w_13 < 112) {
                        alignas(8) unsigned int word_13[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_13[0])) : "r"(pslot_3 + (unsigned int)(3584 + w_13 * 4)));
                        int sf_offset_15 = ((prev_sf_3 >> 7) * 112 + w_13) * 512 + (prev_sf_3 & 31) * 16 + (prev_sf_3 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_15)[0] = word_13[0];
                    }
                    int w_14 = 64 + lane;
                    if (w_14 < 112) {
                        alignas(8) unsigned int word_14[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_14[0])) : "r"(pslot_3 + (unsigned int)(3584 + w_14 * 4)));
                        int sf_offset_16 = ((prev_sf_3 >> 7) * 112 + w_14) * 512 + (prev_sf_3 & 31) * 16 + (prev_sf_3 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_16)[0] = word_14[0];
                    }
                    int w_15 = 96 + lane;
                    if (w_15 < 112) {
                        alignas(8) unsigned int word_15[1];
                        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&word_15[0])) : "r"(pslot_3 + (unsigned int)(3584 + w_15 * 4)));
                        int sf_offset_17 = ((prev_sf_3 >> 7) * 112 + w_15) * 512 + (prev_sf_3 & 31) * 16 + (prev_sf_3 >> 5 & 3) * 4;
                        reinterpret_cast<unsigned int*>(pool_sf + sf_offset_17)[0] = word_15[0];
                    }
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile("cp.async.bulk.wait_group 0;");
                        asm volatile("fence.proxy.async.global;" ::: "memory");
                        asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(fc1_ready) + (prev_block_3))), "r"(static_cast<unsigned int>(1)) : "memory");
                    }
                }
            }
            int stale_rows_3 = metadata_ready[1 + (meta_copy_3 ^ 1)];
            #pragma unroll 1
            for (int r_3 = gw_3 * 32 + lane; r_3 < stale_rows_3; r_3 += gcount_3 * 32) {
                token_src_metadata[(r_3 >> 4 << 5) + ((meta_copy_3 ^ 1) << 4) + (r_3 & 15)] = -9223372034707292160ll;
            }
            asm volatile("barrier.sync 4, 288;" ::: "memory");
            if (bid == 0) {
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int t0_3 = 96 + lane;
                #pragma unroll 1
                for (int i_14 = t0_3; i_14 < block_words; i_14 += 128) {
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_ready)) + (i_14))), "r"(static_cast<unsigned int>(0)) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(fc1_done)) + (i_14))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_15 = t0_3; i_15 < e_pad; i_15 += 128) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(sizes)) + (i_15))), "r"(static_cast<unsigned int>(0)) : "memory");
                }
                #pragma unroll 1
                for (int i_16 = t0_3; i_16 < size_counter_words; i_16 += 128) {
                    router_size_counter[i_16] = 0;
                }
                if (t0_3 == 0) {
                    asm volatile("st.relaxed.sys.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready))), "r"(static_cast<unsigned int>((unsigned int)(meta_launch_3 + 1))) : "memory");
                    asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"((reinterpret_cast<unsigned int*>(reinterpret_cast<unsigned int*>(metadata_ready)) + (1 + meta_copy_3))), "r"(static_cast<unsigned int>((unsigned int)(pool_expert_base[11] + expert_counts[11]))) : "memory");
                }
                asm volatile("barrier.sync 3, 128;" ::: "memory");
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.exclusive.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(576));
    }
}

} // extern "C"
