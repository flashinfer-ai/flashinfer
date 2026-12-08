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

__device__ __forceinline__ void mbarrier_wait_token(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait(mbar_addr, phase);
    }
}


__device__ __forceinline__ uint32_t mbarrier_test_wait(int mbar_addr, int phase) {
    uint32_t token;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, P1;\n\t"
        "}\n"
        : "=r"(token)
        : "r"(mbar_addr), "r"(phase) : "memory");
    return token;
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


__device__ __forceinline__ float max_noftz(float a, float b) {
    float c;
    asm("max.f32 %0, %1, %2;" : "=f"(c) : "f"(a), "f"(b));
    return c;
}


__device__ __forceinline__ float2 ex2_emulation_f32x2_value(float2 value) {
    const float c0 = 1.0f, c1 = 0.695146143436431884765625f;
    const float c2 = 0.227564394474029541015625f, c3 = 0.077119089663028717041015625f;
    const float magic = 12582912.0f;
    float x0 = max_noftz(value.x, -127.0f), x1 = max_noftz(value.y, -127.0f);
    float2 xc2 = make_float2(x0, x1), magic2 = make_float2(magic, magic);
    float2 xr2;
    asm("add.rm.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xr2)
        : "l"(*(unsigned long long*)&xc2), "l"(*(unsigned long long*)&magic2));
    float2 c3_2 = make_float2(c3, c3), c2_2 = make_float2(c2, c2);
    float2 c1_2 = make_float2(c1, c1), c0_2 = make_float2(c0, c0);
    float2 xrb2, xfrac2;
    asm("sub.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xrb2)
        : "l"(*(unsigned long long*)&xr2), "l"(*(unsigned long long*)&magic2));
    asm("sub.rn.ftz.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&xfrac2)
        : "l"(*(unsigned long long*)&xc2), "l"(*(unsigned long long*)&xrb2));
    float2 poly2;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(*(unsigned long long*)&poly2)
        : "l"(*(unsigned long long*)&c3_2), "l"(*(unsigned long long*)&xfrac2), "l"(*(unsigned long long*)&c2_2));
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(*(unsigned long long*)&poly2)
        : "l"(*(unsigned long long*)&poly2), "l"(*(unsigned long long*)&xfrac2), "l"(*(unsigned long long*)&c1_2));
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;" : "=l"(*(unsigned long long*)&poly2)
        : "l"(*(unsigned long long*)&poly2), "l"(*(unsigned long long*)&xfrac2), "l"(*(unsigned long long*)&c0_2));
    int x0r_i, x1r_i, p0_i, p1_i;
    asm("mov.b64 {%0, %1}, %2;" : "=r"(x0r_i), "=r"(x1r_i) : "l"(*(unsigned long long*)&xr2));
    asm("mov.b64 {%0, %1}, %2;" : "=r"(p0_i), "=r"(p1_i) : "l"(*(unsigned long long*)&poly2));
    float r0, r1;
    asm("mov.b32 %0, %1;" : "=f"(r0) : "r"((x0r_i << 23) + p0_i));
    asm("mov.b32 %0, %1;" : "=f"(r1) : "r"((x1r_i << 23) + p1_i));
    return make_float2(r0, r1);
}



__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    return r;
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)




__device__ __forceinline__ void tma_2d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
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


extern "C" {

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_trtllm_mla_blackwell_45e12c35798e9b7a4667(const __grid_constant__ CUtensorMap tmap_q, const __grid_constant__ CUtensorMap tmap_k, const __grid_constant__ CUtensorMap tmap_v, __nv_bfloat16* __restrict__ partial_O, float* __restrict__ partial_stats, __nv_bfloat16* __restrict__ O, float* __restrict__ LSE, int* __restrict__ seq_lens_kv, int* __restrict__ work_batch_indices, int* __restrict__ page_table, float softmax_scale_log2, float bmm2_scale, int num_split, int num_queries, int max_pages_per_seq, int q_len)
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
    #define q_full_addr (mbar_base + 0)
    #define q_empty_addr (mbar_base + 8)
    #define k_full_addr (mbar_base + 16)
    #define k_empty_addr (mbar_base + 32)
    #define v_full_addr (mbar_base + 48)
    #define v_empty_addr (mbar_base + 64)
    #define s_full_addr (mbar_base + 80)
    #define s_empty_addr (mbar_base + 96)
    #define p_full_addr (mbar_base + 112)
    #define p_empty_addr (mbar_base + 128)
    #define o_empty_addr (mbar_base + 144)
    #define sum_ready_addr (mbar_base + 152)
    #define o_full_addr (mbar_base + 160)
    #define o_done_lo_addr (mbar_base + 176)
    #define o_done_hi_addr (mbar_base + 184)
    #define partial_results_ready_addr (mbar_base + 192)
    #define q_pair_ready_addr (mbar_base + 200)
    #define tmem_dealloc_peer_addr (mbar_base + 208)
    #define tmem_epoch_ready_addr (mbar_base + 216)
    #define work_full_addr (mbar_base + 224)
    #define work_empty_addr (mbar_base + 240)
    #define throttle_full_addr (mbar_base + 256)
    #define throttle_empty_addr (mbar_base + 272)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_q_addr = smem + 1024;
    uint8_t* smem_k = reinterpret_cast<uint8_t*>(smem_raw + 41984);
    const int smem_k_addr = smem + 41984;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 123904);
    const int smem_v_addr = smem + 123904;
    float* smem_stats_max = reinterpret_cast<float*>(smem_raw + 189440);
    const int smem_stats_max_addr = smem + 189440;
    float* smem_stats_sum = reinterpret_cast<float*>(smem_raw + 191488);
    const int smem_stats_sum_addr = smem + 191488;
    unsigned int* work_response = reinterpret_cast<unsigned int*>(smem_raw + 192768);
    const int work_response_addr = smem + 192768;
    uint8_t* smem_p = reinterpret_cast<uint8_t*>(smem_raw + 193536);
    const int smem_p_addr = smem + 193536;
    unsigned int* smem_epi = reinterpret_cast<unsigned int*>(smem_raw + 209920);
    const int smem_epi_addr = smem + 209920;

    // Kernel setup ops
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_q))) : "memory"); }
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_k))) : "memory"); }
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_v))) : "memory"); }
    if (warp == 10) {
        if (elect_sync()) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(seq_lens_kv + blockIdx.y / q_len)));
            int hint_q_row = blockIdx.y * 128 + cta_rank * 64;
            asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)) : "memory");
            asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(128)), "r"((int)(hint_q_row)) : "memory");
            asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(256)), "r"((int)(hint_q_row)) : "memory");
            asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(384)), "r"((int)(hint_q_row)) : "memory");
            asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(512)), "r"((int)(hint_q_row)) : "memory");
        }
    }

    // Mbarrier init (36 barriers at smem_raw[0..288))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // q_empty: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // --- pipeline 'k_pipe' ---
            // k_full: 2 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            // --- pipeline 'v_pipe' ---
            // v_full: 2 barriers, init_count=1
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // v_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            // s_empty: 2 barriers, init_count=16
            mbarrier_init(smem + 96, 16);
            mbarrier_init(smem + 104, 16);
            // p_full: 2 barriers, init_count=16
            mbarrier_init(smem + 112, 16);
            mbarrier_init(smem + 120, 16);
            // p_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            // o_empty: 1 barriers, init_count=8
            mbarrier_init(smem + 144, 8);
            // sum_ready: 1 barriers, init_count=256
            mbarrier_init(smem + 152, 256);
            // o_full: 2 barriers, init_count=1
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            // o_done_lo: 1 barriers, init_count=1
            mbarrier_init(smem + 176, 1);
            // o_done_hi: 1 barriers, init_count=1
            mbarrier_init(smem + 184, 1);
            // partial_results_ready: 1 barriers, init_count=256
            mbarrier_init(smem + 192, 256);
            // q_pair_ready: 1 barriers, init_count=64
            mbarrier_init(smem + 200, 64);
            // tmem_dealloc_peer: 1 barriers, init_count=32
            mbarrier_init(smem + 208, 32);
            // tmem_epoch_ready: 1 barriers, init_count=256
            mbarrier_init(smem + 216, 256);
            // --- pipeline 'work_pipe' ---
            // work_full: 2 barriers, init_count=1
            mbarrier_init(smem + 224, 1);
            mbarrier_init(smem + 232, 1);
            // work_empty: 2 barriers, init_count=672
            mbarrier_init(smem + 240, 672);
            mbarrier_init(smem + 248, 672);
            // --- pipeline 'throttle_pipe' ---
            // throttle_full: 2 barriers, init_count=32
            mbarrier_init(smem + 256, 32);
            mbarrier_init(smem + 264, 32);
            // throttle_empty: 2 barriers, init_count=32
            mbarrier_init(smem + 272, 32);
            mbarrier_init(smem + 280, 32);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 288);
    if (warp == 0) {
        int _tmem_hold = smem + 288;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_tmem_scratch = taddr;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 112;");
    }

    // ---- Role: softmax_wg ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 200;");
        { // softmax_wg_main
            const int tmem_row_base = warp % 2 * 32;
            const int tmem_lane_base = warp % 4 * 32;
            const int score_half = warp / 2;
            const int my_row = tmem_row_base + lane;
            const int n_half = warp % 4 / 2;
            const int o_tmem_row_base = warp % 4 * 32;
            const int corr_row = o_tmem_row_base << 16;
            unsigned int softmax_work_stage = 0;
            int softmax_tiles = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int unit_row = blockIdx.y;
            unsigned int _phase_o_done_hi_0 = 0;
            unsigned int _phase_sum_ready_0 = 0;
            unsigned int _phase_partial_results_ready_0 = 0;
            unsigned int _phase_work_full = 0;
            #pragma unroll 1
            for (int _unit = 0; _unit < num_queries; _unit++) {
                int ukeys_raw = seq_lens_kv[unit_row / q_len] - q_len + unit_row % q_len + 1;
                int ukeys = ((ukeys_raw > 0) ? ukeys_raw : 0);
                int my_n_tiles = (ukeys + 128 - 1) / 128;
                float row_max_val = -CUDART_INF_F;
                float row_sum_val = 0.0f;
                #pragma unroll 1
                for (int tile = 0; tile < my_n_tiles; tile++) {
                    int phase = (softmax_tiles + tile) % 2;
                    alignas(8) float sv[32];
                    float local_max = -CUDART_INF_F;
                    int s_off = ((phase != 0) ? 128 : 0);
                    int s_base = taddr + (unsigned int)s_off + (unsigned int)(tmem_lane_base << 16);
                    int tail_valid = ukeys - tile * 128;
                    int local_tail_raw = tail_valid - score_half * 64;
                    int local_tail_hi = ((local_tail_raw > 64) ? 64 : local_tail_raw);
                    int local_tail = ((local_tail_hi < 0) ? 0 : local_tail_hi);
                    int _stage_s_full = (int)((unsigned int)(softmax_tiles + tile) % 2);
                    int _parity_s_full = (int)((unsigned int)(softmax_tiles + tile) / 2 % 2);
                    uint32_t _mbar_token_2 = mbarrier_test_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                    int _stage_s_full_1 = (int)((unsigned int)(softmax_tiles + tile) % 2);
                    int _parity_s_full_1 = (int)((unsigned int)(softmax_tiles + tile) / 2 % 2);
                    mbarrier_wait_token(s_full_addr + (_stage_s_full_1) * 8, _parity_s_full_1, _mbar_token_2);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                        : "r"(s_base));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    int sm_tail = ((local_tail > 32) ? 32 : local_tail);
                    if (sm_tail < 32) {
                        uint32_t _thresh_mask_0;
                        {
                            int _lim_1 = sm_tail;
                            if (_lim_1 <= 0) { _thresh_mask_0 = 0u; }
                            else if (_lim_1 >= 32) { _thresh_mask_0 = 0xFFFFFFFFu; }
                            else {
                                asm volatile("{"
                                    ".reg .u32 t;\n\t"
                                    "shl.b32 t, 1, %1;\n\t"
                                    "add.u32 %0, t, -1;\n\t"
                                    "}" : "=r"(_thresh_mask_0) : "r"(_lim_1));
                            }
                        }
                        if (!(_thresh_mask_0 & (1u << 0))) sv[0] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 1))) sv[1] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 2))) sv[2] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 3))) sv[3] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 4))) sv[4] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 5))) sv[5] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 6))) sv[6] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 7))) sv[7] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 8))) sv[8] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 9))) sv[9] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 10))) sv[10] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 11))) sv[11] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 12))) sv[12] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 13))) sv[13] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 14))) sv[14] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 15))) sv[15] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 16))) sv[16] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 17))) sv[17] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 18))) sv[18] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 19))) sv[19] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 20))) sv[20] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 21))) sv[21] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 22))) sv[22] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 23))) sv[23] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 24))) sv[24] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 25))) sv[25] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 26))) sv[26] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 27))) sv[27] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 28))) sv[28] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 29))) sv[29] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 30))) sv[30] = -CUDART_INF_F;
                        if (!(_thresh_mask_0 & (1u << 31))) sv[31] = -CUDART_INF_F;
                    }
                    float _max3_4;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_4) : "f"(sv[0]), "f"(sv[1]), "f"(sv[2]));
                    float _max3_5;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_5) : "f"(sv[3]), "f"(sv[4]), "f"(sv[5]));
                    float _max3_6;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_6) : "f"(sv[6]), "f"(sv[7]), "f"(sv[8]));
                    float _max3_3;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_3) : "f"(_max3_4), "f"(_max3_5), "f"(_max3_6));
                    float _max3_8;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_8) : "f"(sv[9]), "f"(sv[10]), "f"(sv[11]));
                    float _max3_9;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_9) : "f"(sv[12]), "f"(sv[13]), "f"(sv[14]));
                    float _max3_10;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_10) : "f"(sv[15]), "f"(sv[16]), "f"(sv[17]));
                    float _max3_7;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_7) : "f"(_max3_8), "f"(_max3_9), "f"(_max3_10));
                    float _max3_12;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_12) : "f"(sv[18]), "f"(sv[19]), "f"(sv[20]));
                    float _max3_13;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_13) : "f"(sv[21]), "f"(sv[22]), "f"(sv[23]));
                    float _max3_14;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_14) : "f"(sv[24]), "f"(sv[25]), "f"(sv[26]));
                    float _max3_11;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_11) : "f"(_max3_12), "f"(_max3_13), "f"(_max3_14));
                    float _max3_2;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_2) : "f"(_max3_3), "f"(_max3_7), "f"(_max3_11));
                    float _max3_15;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_15) : "f"(sv[27]), "f"(sv[28]), "f"(sv[29]));
                    local_max = max_noftz(_max3_2, max_noftz(_max3_15, max_noftz(sv[30], sv[31])));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(s_empty_addr + ((int)((unsigned int)(softmax_tiles + tile) % 2)) * 8), "r"(0) : "memory");
                    }
                    int pair_max_idx = phase * 256 + score_half * 128 + my_row;
                    smem_stats_max[pair_max_idx] = local_max;
                    if (warp % 2 == 0) {
                        asm volatile("barrier.sync 6, 128;" ::: "memory");
                    } else {
                        asm volatile("barrier.sync 7, 128;" ::: "memory");
                    }
                    float mx_c = smem_stats_max[phase * 256 + score_half * 128 + 64 + my_row];
                    float mx_s2 = smem_stats_max[phase * 256 + (1 - score_half) * 128 + my_row];
                    float mx_c2 = smem_stats_max[phase * 256 + (1 - score_half) * 128 + 64 + my_row];
                    float new_max;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(new_max) : "f"(local_max), "f"(mx_c), "f"(mx_s2));
                    new_max = max_noftz(new_max, mx_c2);
                    new_max = max_noftz(new_max, row_max_val);
                    float lazy_delta = softmax_scale_log2 * (row_max_val - new_max);
                    new_max = ((lazy_delta < -8.0f) ? new_max : row_max_val);
                    float delta = softmax_scale_log2 * (row_max_val - new_max);
                    float exp_delta = approx_exp2(delta);
                    float acc_scale = ((row_max_val > -CUDART_INF_F) ? exp_delta : 1.0f);
                    row_max_val = new_max;
                    float safe_max = ((new_max == -CUDART_INF_F) ? 0.0f : new_max);
                    float max_scaled = safe_max * softmax_scale_log2;
                    float neg_max_scaled = -max_scaled;
                    const float2 _fma_b2_16 = {softmax_scale_log2, softmax_scale_log2};
                    const float2 _fma_c2_17 = {neg_max_scaled, neg_max_scaled};
                    float2 _fma_pair_18 = fma_f32x2(make_float2(sv[0], sv[1]), _fma_b2_16, _fma_c2_17);
                    sv[0] = _fma_pair_18.x;
                    sv[1] = _fma_pair_18.y;
                    float2 _fma_pair_19 = fma_f32x2(make_float2(sv[2], sv[3]), _fma_b2_16, _fma_c2_17);
                    sv[2] = _fma_pair_19.x;
                    sv[3] = _fma_pair_19.y;
                    float2 _fma_pair_20 = fma_f32x2(make_float2(sv[4], sv[5]), _fma_b2_16, _fma_c2_17);
                    sv[4] = _fma_pair_20.x;
                    sv[5] = _fma_pair_20.y;
                    float2 _fma_pair_21 = fma_f32x2(make_float2(sv[6], sv[7]), _fma_b2_16, _fma_c2_17);
                    sv[6] = _fma_pair_21.x;
                    sv[7] = _fma_pair_21.y;
                    float2 _fma_pair_22 = fma_f32x2(make_float2(sv[8], sv[9]), _fma_b2_16, _fma_c2_17);
                    sv[8] = _fma_pair_22.x;
                    sv[9] = _fma_pair_22.y;
                    float2 _fma_pair_23 = fma_f32x2(make_float2(sv[10], sv[11]), _fma_b2_16, _fma_c2_17);
                    sv[10] = _fma_pair_23.x;
                    sv[11] = _fma_pair_23.y;
                    float2 _fma_pair_24 = fma_f32x2(make_float2(sv[12], sv[13]), _fma_b2_16, _fma_c2_17);
                    sv[12] = _fma_pair_24.x;
                    sv[13] = _fma_pair_24.y;
                    float2 _fma_pair_25 = fma_f32x2(make_float2(sv[14], sv[15]), _fma_b2_16, _fma_c2_17);
                    sv[14] = _fma_pair_25.x;
                    sv[15] = _fma_pair_25.y;
                    float2 _fma_pair_26 = fma_f32x2(make_float2(sv[16], sv[17]), _fma_b2_16, _fma_c2_17);
                    sv[16] = _fma_pair_26.x;
                    sv[17] = _fma_pair_26.y;
                    float2 _fma_pair_27 = fma_f32x2(make_float2(sv[18], sv[19]), _fma_b2_16, _fma_c2_17);
                    sv[18] = _fma_pair_27.x;
                    sv[19] = _fma_pair_27.y;
                    float2 _fma_pair_28 = fma_f32x2(make_float2(sv[20], sv[21]), _fma_b2_16, _fma_c2_17);
                    sv[20] = _fma_pair_28.x;
                    sv[21] = _fma_pair_28.y;
                    float2 _fma_pair_29 = fma_f32x2(make_float2(sv[22], sv[23]), _fma_b2_16, _fma_c2_17);
                    sv[22] = _fma_pair_29.x;
                    sv[23] = _fma_pair_29.y;
                    float2 _fma_pair_30 = fma_f32x2(make_float2(sv[24], sv[25]), _fma_b2_16, _fma_c2_17);
                    sv[24] = _fma_pair_30.x;
                    sv[25] = _fma_pair_30.y;
                    float2 _fma_pair_31 = fma_f32x2(make_float2(sv[26], sv[27]), _fma_b2_16, _fma_c2_17);
                    sv[26] = _fma_pair_31.x;
                    sv[27] = _fma_pair_31.y;
                    float2 _fma_pair_32 = fma_f32x2(make_float2(sv[28], sv[29]), _fma_b2_16, _fma_c2_17);
                    sv[28] = _fma_pair_32.x;
                    sv[29] = _fma_pair_32.y;
                    float2 _fma_pair_33 = fma_f32x2(make_float2(sv[30], sv[31]), _fma_b2_16, _fma_c2_17);
                    sv[30] = _fma_pair_33.x;
                    sv[31] = _fma_pair_33.y;
                    #pragma unroll
                    for (int _le = 0; _le < 24; _le++) {
                        sv[_le] = approx_exp2(sv[_le]);
                    }
                    float2 _exp2_pair_34 = ex2_emulation_f32x2_value(make_float2(sv[24], sv[25]));
                    sv[24] = _exp2_pair_34.x;
                    sv[25] = _exp2_pair_34.y;
                    float2 _exp2_pair_35 = ex2_emulation_f32x2_value(make_float2(sv[26], sv[27]));
                    sv[26] = _exp2_pair_35.x;
                    sv[27] = _exp2_pair_35.y;
                    float2 _exp2_pair_36 = ex2_emulation_f32x2_value(make_float2(sv[28], sv[29]));
                    sv[28] = _exp2_pair_36.x;
                    sv[29] = _exp2_pair_36.y;
                    float2 _exp2_pair_37 = ex2_emulation_f32x2_value(make_float2(sv[30], sv[31]));
                    sv[30] = _exp2_pair_37.x;
                    sv[31] = _exp2_pair_37.y;
                    float local_sum = 0.0f;
                    local_sum = sv[0] + sv[4] + sv[8] + sv[12] + sv[16] + sv[20] + sv[24] + sv[28] + (sv[1] + sv[5] + sv[9] + sv[13] + sv[17] + sv[21] + sv[25] + sv[29]) + (sv[2] + sv[6] + sv[10] + sv[14] + sv[18] + sv[22] + sv[26] + sv[30] + (sv[3] + sv[7] + sv[11] + sv[15] + sv[19] + sv[23] + sv[27] + sv[31]));
                    row_sum_val = __fmaf_rn(row_sum_val, acc_scale, local_sum);
                    alignas(8) unsigned int p_pack[8];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[0]), "f"(sv[1]),
                                               "f"(sv[2]), "f"(sv[3]));
                        p_pack[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[4]), "f"(sv[5]),
                                               "f"(sv[6]), "f"(sv[7]));
                        p_pack[1] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[8]), "f"(sv[9]),
                                               "f"(sv[10]), "f"(sv[11]));
                        p_pack[2] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[12]), "f"(sv[13]),
                                               "f"(sv[14]), "f"(sv[15]));
                        p_pack[3] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[16]), "f"(sv[17]),
                                               "f"(sv[18]), "f"(sv[19]));
                        p_pack[4] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[20]), "f"(sv[21]),
                                               "f"(sv[22]), "f"(sv[23]));
                        p_pack[5] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[24]), "f"(sv[25]),
                                               "f"(sv[26]), "f"(sv[27]));
                        p_pack[6] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv[28]), "f"(sv[29]),
                                               "f"(sv[30]), "f"(sv[31]));
                        p_pack[7] = _packed;
                    }
                    int _stage_p_empty = (int)((unsigned int)(softmax_tiles + tile) % 2);
                    int _parity_p_empty = (int)((unsigned int)(softmax_tiles + tile) / 2 % 2) ^ 1;
                    mbarrier_wait(p_empty_addr + (_stage_p_empty) * 8, _parity_p_empty);
                    #pragma unroll
                    for (int px_c = 0; px_c < 2; px_c++) {
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_p_addr + (unsigned int)(phase * 8192) + (unsigned int)(my_row * 128 + (score_half * 64 + px_c * 16) ^ (my_row * 128 + (score_half * 64 + px_c * 16) >> 7 & 7) << 4))), "r"(p_pack[4 * px_c]), "r"(p_pack[4 * px_c + 1]), "r"(p_pack[4 * px_c + 2]), "r"(p_pack[4 * px_c + 3]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(p_full_addr + ((int)((unsigned int)(softmax_tiles + tile) % 2)) * 8), "r"(0) : "memory");
                    }
                }
                smem_stats_sum[my_row * 4 + score_half * 2] = row_sum_val;
                if (score_half == 0) {
                    smem_stats_sum[256 + my_row] = row_max_val;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(sum_ready_addr);
                mbarrier_wait(o_done_hi_addr, _phase_o_done_hi_0);
                _phase_o_done_hi_0 ^= 1;
                mbarrier_wait(sum_ready_addr, _phase_sum_ready_0);
                _phase_sum_ready_0 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;");
                float fs0 = smem_stats_sum[my_row * 4];
                float fs1 = smem_stats_sum[my_row * 4 + 1];
                float fs2 = smem_stats_sum[my_row * 4 + 2];
                float fs3 = smem_stats_sum[my_row * 4 + 3];
                float total_sum = fs0 + fs1 + (fs2 + fs3);
                float safe_sum = ((total_sum > 0.0f) ? total_sum : 1.0f);
                float output_scale = approx_rcp(safe_sum);
                int epi_base_w = warp * 512;
                int epi_wbase = warp * 2048 + lane * 64;
                int epi_wkey = lane >> 1 & 3;
                int epi_rq = lane >> 2;
                int epi_s = lane & 3;
                int o_base_epi = taddr + 256 + 128 + (unsigned int)corr_row;
                alignas(8) float _tmem_load_0[64];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_0[0]), "=f"(_tmem_load_0[1]), "=f"(_tmem_load_0[2]), "=f"(_tmem_load_0[3]), "=f"(_tmem_load_0[4]), "=f"(_tmem_load_0[5]), "=f"(_tmem_load_0[6]), "=f"(_tmem_load_0[7]), "=f"(_tmem_load_0[8]), "=f"(_tmem_load_0[9]), "=f"(_tmem_load_0[10]), "=f"(_tmem_load_0[11]), "=f"(_tmem_load_0[12]), "=f"(_tmem_load_0[13]), "=f"(_tmem_load_0[14]), "=f"(_tmem_load_0[15]), "=f"(_tmem_load_0[16]), "=f"(_tmem_load_0[17]), "=f"(_tmem_load_0[18]), "=f"(_tmem_load_0[19]), "=f"(_tmem_load_0[20]), "=f"(_tmem_load_0[21]), "=f"(_tmem_load_0[22]), "=f"(_tmem_load_0[23]), "=f"(_tmem_load_0[24]), "=f"(_tmem_load_0[25]), "=f"(_tmem_load_0[26]), "=f"(_tmem_load_0[27]), "=f"(_tmem_load_0[28]), "=f"(_tmem_load_0[29]), "=f"(_tmem_load_0[30]), "=f"(_tmem_load_0[31])
                    : "r"(o_base_epi));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_0[32]), "=f"(_tmem_load_0[33]), "=f"(_tmem_load_0[34]), "=f"(_tmem_load_0[35]), "=f"(_tmem_load_0[36]), "=f"(_tmem_load_0[37]), "=f"(_tmem_load_0[38]), "=f"(_tmem_load_0[39]), "=f"(_tmem_load_0[40]), "=f"(_tmem_load_0[41]), "=f"(_tmem_load_0[42]), "=f"(_tmem_load_0[43]), "=f"(_tmem_load_0[44]), "=f"(_tmem_load_0[45]), "=f"(_tmem_load_0[46]), "=f"(_tmem_load_0[47]), "=f"(_tmem_load_0[48]), "=f"(_tmem_load_0[49]), "=f"(_tmem_load_0[50]), "=f"(_tmem_load_0[51]), "=f"(_tmem_load_0[52]), "=f"(_tmem_load_0[53]), "=f"(_tmem_load_0[54]), "=f"(_tmem_load_0[55]), "=f"(_tmem_load_0[56]), "=f"(_tmem_load_0[57]), "=f"(_tmem_load_0[58]), "=f"(_tmem_load_0[59]), "=f"(_tmem_load_0[60]), "=f"(_tmem_load_0[61]), "=f"(_tmem_load_0[62]), "=f"(_tmem_load_0[63])
                    : "r"(o_base_epi + 32));
                alignas(8) float _tmem_load_1[64];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_1[0]), "=f"(_tmem_load_1[1]), "=f"(_tmem_load_1[2]), "=f"(_tmem_load_1[3]), "=f"(_tmem_load_1[4]), "=f"(_tmem_load_1[5]), "=f"(_tmem_load_1[6]), "=f"(_tmem_load_1[7]), "=f"(_tmem_load_1[8]), "=f"(_tmem_load_1[9]), "=f"(_tmem_load_1[10]), "=f"(_tmem_load_1[11]), "=f"(_tmem_load_1[12]), "=f"(_tmem_load_1[13]), "=f"(_tmem_load_1[14]), "=f"(_tmem_load_1[15]), "=f"(_tmem_load_1[16]), "=f"(_tmem_load_1[17]), "=f"(_tmem_load_1[18]), "=f"(_tmem_load_1[19]), "=f"(_tmem_load_1[20]), "=f"(_tmem_load_1[21]), "=f"(_tmem_load_1[22]), "=f"(_tmem_load_1[23]), "=f"(_tmem_load_1[24]), "=f"(_tmem_load_1[25]), "=f"(_tmem_load_1[26]), "=f"(_tmem_load_1[27]), "=f"(_tmem_load_1[28]), "=f"(_tmem_load_1[29]), "=f"(_tmem_load_1[30]), "=f"(_tmem_load_1[31])
                    : "r"(o_base_epi + 64));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_1[32]), "=f"(_tmem_load_1[33]), "=f"(_tmem_load_1[34]), "=f"(_tmem_load_1[35]), "=f"(_tmem_load_1[36]), "=f"(_tmem_load_1[37]), "=f"(_tmem_load_1[38]), "=f"(_tmem_load_1[39]), "=f"(_tmem_load_1[40]), "=f"(_tmem_load_1[41]), "=f"(_tmem_load_1[42]), "=f"(_tmem_load_1[43]), "=f"(_tmem_load_1[44]), "=f"(_tmem_load_1[45]), "=f"(_tmem_load_1[46]), "=f"(_tmem_load_1[47]), "=f"(_tmem_load_1[48]), "=f"(_tmem_load_1[49]), "=f"(_tmem_load_1[50]), "=f"(_tmem_load_1[51]), "=f"(_tmem_load_1[52]), "=f"(_tmem_load_1[53]), "=f"(_tmem_load_1[54]), "=f"(_tmem_load_1[55]), "=f"(_tmem_load_1[56]), "=f"(_tmem_load_1[57]), "=f"(_tmem_load_1[58]), "=f"(_tmem_load_1[59]), "=f"(_tmem_load_1[60]), "=f"(_tmem_load_1[61]), "=f"(_tmem_load_1[62]), "=f"(_tmem_load_1[63])
                    : "r"(o_base_epi + 96));
                float final_scale = output_scale * bmm2_scale;
                alignas(8) unsigned int packed_epi_0[16];
                const float2 _scale2_38 = {final_scale, final_scale};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_0 + 0))[_ls], _scale2_38);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_0[_lp*2 + 0], _tmem_load_0[_lp*2+1 + 0]));
                    packed_epi_0[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_0 = 0; j_0 < 16; j_0 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase + (epi_wkey ^ j_0 / 4) * 16)), "r"(packed_epi_0[j_0]), "r"(packed_epi_0[j_0 + 1]), "r"(packed_epi_0[j_0 + 2]), "r"(packed_epi_0[j_0 + 3]) : "memory");
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                #pragma unroll
                for (int i_0 = 0; i_0 < 4; i_0++) {
                    int epi_r_0 = i_0 * 8 + epi_rq;
                    alignas(8) unsigned int smem_regs[4];
                    #pragma unroll
                    for (int _lr = 0; _lr < 4; _lr++) {
                        smem_regs[_lr] = smem_epi[epi_base_w + epi_r_0 * 16 + (epi_s ^ epi_r_0 >> 1 & 3) * 4 + _lr];
                    }
                    int epi_head_0 = cta_rank * 64 + tmem_row_base + epi_r_0;
                    int epi_col_0 = 256 + epi_s * 8;
                    reinterpret_cast<int4*>(O + ((unit_row * 128 + epi_head_0) * 512 + n_half * 128 + epi_col_0))[0] = reinterpret_cast<int4*>(smem_regs)[0];
                }
                __syncwarp();
                alignas(8) unsigned int packed_epi_1[16];
                const float2 _scale2_39 = {final_scale, final_scale};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_0 + 32))[_ls], _scale2_39);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_0[_lp*2 + 32], _tmem_load_0[_lp*2+1 + 32]));
                    packed_epi_1[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_1 = 0; j_1 < 16; j_1 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase + (epi_wkey ^ j_1 / 4) * 16)), "r"(packed_epi_1[j_1]), "r"(packed_epi_1[j_1 + 1]), "r"(packed_epi_1[j_1 + 2]), "r"(packed_epi_1[j_1 + 3]) : "memory");
                }
                __syncwarp();
                #pragma unroll
                for (int i_1 = 0; i_1 < 4; i_1++) {
                    int epi_r_1 = i_1 * 8 + epi_rq;
                    alignas(8) unsigned int smem_regs_1[4];
                    #pragma unroll
                    for (int _lr_1 = 0; _lr_1 < 4; _lr_1++) {
                        smem_regs_1[_lr_1] = smem_epi[epi_base_w + epi_r_1 * 16 + (epi_s ^ epi_r_1 >> 1 & 3) * 4 + _lr_1];
                    }
                    int epi_head_1 = cta_rank * 64 + tmem_row_base + epi_r_1;
                    int epi_col_1 = 288 + epi_s * 8;
                    reinterpret_cast<int4*>(O + ((unit_row * 128 + epi_head_1) * 512 + n_half * 128 + epi_col_1))[0] = reinterpret_cast<int4*>(smem_regs_1)[0];
                }
                __syncwarp();
                alignas(8) unsigned int packed_epi_2[16];
                const float2 _scale2_40 = {final_scale, final_scale};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_1 + 0))[_ls], _scale2_40);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_1[_lp*2 + 0], _tmem_load_1[_lp*2+1 + 0]));
                    packed_epi_2[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_2 = 0; j_2 < 16; j_2 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase + (epi_wkey ^ j_2 / 4) * 16)), "r"(packed_epi_2[j_2]), "r"(packed_epi_2[j_2 + 1]), "r"(packed_epi_2[j_2 + 2]), "r"(packed_epi_2[j_2 + 3]) : "memory");
                }
                __syncwarp();
                #pragma unroll
                for (int i_2 = 0; i_2 < 4; i_2++) {
                    int epi_r_2 = i_2 * 8 + epi_rq;
                    alignas(8) unsigned int smem_regs_2[4];
                    #pragma unroll
                    for (int _lr_2 = 0; _lr_2 < 4; _lr_2++) {
                        smem_regs_2[_lr_2] = smem_epi[epi_base_w + epi_r_2 * 16 + (epi_s ^ epi_r_2 >> 1 & 3) * 4 + _lr_2];
                    }
                    int epi_head_2 = cta_rank * 64 + tmem_row_base + epi_r_2;
                    int epi_col_2 = 320 + epi_s * 8;
                    reinterpret_cast<int4*>(O + ((unit_row * 128 + epi_head_2) * 512 + n_half * 128 + epi_col_2))[0] = reinterpret_cast<int4*>(smem_regs_2)[0];
                }
                __syncwarp();
                alignas(8) unsigned int packed_epi_3[16];
                const float2 _scale2_41 = {final_scale, final_scale};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_1 + 32))[_ls], _scale2_41);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_1[_lp*2 + 32], _tmem_load_1[_lp*2+1 + 32]));
                    packed_epi_3[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_3 = 0; j_3 < 16; j_3 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase + (epi_wkey ^ j_3 / 4) * 16)), "r"(packed_epi_3[j_3]), "r"(packed_epi_3[j_3 + 1]), "r"(packed_epi_3[j_3 + 2]), "r"(packed_epi_3[j_3 + 3]) : "memory");
                }
                __syncwarp();
                #pragma unroll
                for (int i_3 = 0; i_3 < 4; i_3++) {
                    int epi_r_3 = i_3 * 8 + epi_rq;
                    alignas(8) unsigned int smem_regs_3[4];
                    #pragma unroll
                    for (int _lr_3 = 0; _lr_3 < 4; _lr_3++) {
                        smem_regs_3[_lr_3] = smem_epi[epi_base_w + epi_r_3 * 16 + (epi_s ^ epi_r_3 >> 1 & 3) * 4 + _lr_3];
                    }
                    int epi_head_3 = cta_rank * 64 + tmem_row_base + epi_r_3;
                    int epi_col_3 = 352 + epi_s * 8;
                    reinterpret_cast<int4*>(O + ((unit_row * 128 + epi_head_3) * 512 + n_half * 128 + epi_col_3))[0] = reinterpret_cast<int4*>(smem_regs_3)[0];
                }
                __syncwarp();
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(partial_results_ready_addr);
                mbarrier_wait(partial_results_ready_addr, _phase_partial_results_ready_0);
                _phase_partial_results_ready_0 ^= 1;
                softmax_tiles += my_n_tiles;
                mbarrier_wait(work_full_addr + (softmax_work_stage) * 8, _phase_work_full);
                uint32_t clc_valid = 0;
                uint32_t _clc_x;
                uint32_t clc_y;
                uint32_t _clc_z;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(_clc_x), "=r"(clc_y), "=r"(_clc_z), "=r"(clc_valid)
                    : "r"(work_response_addr + softmax_work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (softmax_work_stage) * 8), "r"(0) : "memory");
                softmax_work_stage += 1;
                if (softmax_work_stage == 2) { softmax_work_stage = 0; _phase_work_full ^= 1; }
                if (clc_valid == 0) {
                    break;
                }
                unit_row = (int)clc_y;
            }
        }
    }
    // ---- Role: correction_wg ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
        { // correction_wg_main
            const int tmem_row_base_1 = warp % 2 * 32;
            const int o_tmem_row_base_1 = warp % 4 * 32;
            const int n_half_1 = warp % 4 / 2;
            const int my_row_1 = tmem_row_base_1 + lane;
            const int corr_row_1 = o_tmem_row_base_1 << 16;
            alignas(8) float scrub_zero[128];
            #pragma unroll
            for (int scrub_i = 0; scrub_i < 128; scrub_i++) {
                scrub_zero[scrub_i] = 0.0f;
            }
            #pragma unroll
            for (int scrub_col = 0; scrub_col < 512; scrub_col += 128) {
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x128.b32"
                    " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127, %128};"
                    :: "r"(taddr + (unsigned int)scrub_col + (unsigned int)corr_row_1), "f"(scrub_zero[0]), "f"(scrub_zero[1]), "f"(scrub_zero[2]), "f"(scrub_zero[3]), "f"(scrub_zero[4]), "f"(scrub_zero[5]), "f"(scrub_zero[6]), "f"(scrub_zero[7]), "f"(scrub_zero[8]), "f"(scrub_zero[9]), "f"(scrub_zero[10]), "f"(scrub_zero[11]), "f"(scrub_zero[12]), "f"(scrub_zero[13]), "f"(scrub_zero[14]), "f"(scrub_zero[15]), "f"(scrub_zero[16]), "f"(scrub_zero[17]), "f"(scrub_zero[18]), "f"(scrub_zero[19]), "f"(scrub_zero[20]), "f"(scrub_zero[21]), "f"(scrub_zero[22]), "f"(scrub_zero[23]), "f"(scrub_zero[24]), "f"(scrub_zero[25]), "f"(scrub_zero[26]), "f"(scrub_zero[27]), "f"(scrub_zero[28]), "f"(scrub_zero[29]), "f"(scrub_zero[30]), "f"(scrub_zero[31]), "f"(scrub_zero[32]), "f"(scrub_zero[33]), "f"(scrub_zero[34]), "f"(scrub_zero[35]), "f"(scrub_zero[36]), "f"(scrub_zero[37]), "f"(scrub_zero[38]), "f"(scrub_zero[39]), "f"(scrub_zero[40]), "f"(scrub_zero[41]), "f"(scrub_zero[42]), "f"(scrub_zero[43]), "f"(scrub_zero[44]), "f"(scrub_zero[45]), "f"(scrub_zero[46]), "f"(scrub_zero[47]), "f"(scrub_zero[48]), "f"(scrub_zero[49]), "f"(scrub_zero[50]), "f"(scrub_zero[51]), "f"(scrub_zero[52]), "f"(scrub_zero[53]), "f"(scrub_zero[54]), "f"(scrub_zero[55]), "f"(scrub_zero[56]), "f"(scrub_zero[57]), "f"(scrub_zero[58]), "f"(scrub_zero[59]), "f"(scrub_zero[60]), "f"(scrub_zero[61]), "f"(scrub_zero[62]), "f"(scrub_zero[63]), "f"(scrub_zero[64]), "f"(scrub_zero[65]), "f"(scrub_zero[66]), "f"(scrub_zero[67]), "f"(scrub_zero[68]), "f"(scrub_zero[69]), "f"(scrub_zero[70]), "f"(scrub_zero[71]), "f"(scrub_zero[72]), "f"(scrub_zero[73]), "f"(scrub_zero[74]), "f"(scrub_zero[75]), "f"(scrub_zero[76]), "f"(scrub_zero[77]), "f"(scrub_zero[78]), "f"(scrub_zero[79]), "f"(scrub_zero[80]), "f"(scrub_zero[81]), "f"(scrub_zero[82]), "f"(scrub_zero[83]), "f"(scrub_zero[84]), "f"(scrub_zero[85]), "f"(scrub_zero[86]), "f"(scrub_zero[87]), "f"(scrub_zero[88]), "f"(scrub_zero[89]), "f"(scrub_zero[90]), "f"(scrub_zero[91]), "f"(scrub_zero[92]), "f"(scrub_zero[93]), "f"(scrub_zero[94]), "f"(scrub_zero[95]), "f"(scrub_zero[96]), "f"(scrub_zero[97]), "f"(scrub_zero[98]), "f"(scrub_zero[99]), "f"(scrub_zero[100]), "f"(scrub_zero[101]), "f"(scrub_zero[102]), "f"(scrub_zero[103]), "f"(scrub_zero[104]), "f"(scrub_zero[105]), "f"(scrub_zero[106]), "f"(scrub_zero[107]), "f"(scrub_zero[108]), "f"(scrub_zero[109]), "f"(scrub_zero[110]), "f"(scrub_zero[111]), "f"(scrub_zero[112]), "f"(scrub_zero[113]), "f"(scrub_zero[114]), "f"(scrub_zero[115]), "f"(scrub_zero[116]), "f"(scrub_zero[117]), "f"(scrub_zero[118]), "f"(scrub_zero[119]), "f"(scrub_zero[120]), "f"(scrub_zero[121]), "f"(scrub_zero[122]), "f"(scrub_zero[123]), "f"(scrub_zero[124]), "f"(scrub_zero[125]), "f"(scrub_zero[126]), "f"(scrub_zero[127]));
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;");
            mbarrier_arrive(tmem_epoch_ready_addr);
            asm volatile(
                "{\n\t"
                ".reg .b32 remAddr32;\n\t"
                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                "}"
                :: "r"(tmem_epoch_ready_addr), "r"(cta_rank ^ 1) : "memory");
            unsigned int correction_work_stage = 0;
            int correction_tiles = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int unit_row_1 = blockIdx.y;
            unsigned int _phase_o_done_lo_0 = 0;
            unsigned int _phase_sum_ready_0_1 = 0;
            unsigned int _phase_partial_results_ready_0_1 = 0;
            unsigned int _phase_work_full_1 = 0;
            #pragma unroll 1
            for (int _unit_1 = 0; _unit_1 < num_queries; _unit_1++) {
                int ukeys_raw_1 = seq_lens_kv[unit_row_1 / q_len] - q_len + unit_row_1 % q_len + 1;
                int ukeys_1 = ((ukeys_raw_1 > 0) ? ukeys_raw_1 : 0);
                int my_n_tiles_1 = (ukeys_1 + 128 - 1) / 128;
                float row_max_val_1 = -CUDART_INF_F;
                float row_sum_val_1 = 0.0f;
                #pragma unroll 1
                for (int tile_1 = 0; tile_1 < my_n_tiles_1; tile_1++) {
                    int phase_1 = (correction_tiles + tile_1) % 2;
                    float acc_scale_1 = 1.0f;
                    alignas(8) float sv_1[32];
                    int _stage_s_full_2 = (int)((unsigned int)(correction_tiles + tile_1) % 2);
                    int _parity_s_full_2 = (int)((unsigned int)(correction_tiles + tile_1) / 2 % 2);
                    mbarrier_wait(s_full_addr + (_stage_s_full_2) * 8, _parity_s_full_2);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int s_off_1 = ((phase_1 != 0) ? 128 : 0);
                    int s_base_1 = taddr + (unsigned int)s_off_1 + 32 + (unsigned int)corr_row_1;
                    int tail_valid_1 = ukeys_1 - tile_1 * 128;
                    int local_tail_raw_1 = tail_valid_1 - n_half_1 * 64 - 32;
                    int local_tail_hi_1 = ((local_tail_raw_1 > 32) ? 32 : local_tail_raw_1);
                    int local_tail_1 = ((local_tail_hi_1 < 0) ? 0 : local_tail_hi_1);
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(sv_1[0]), "=f"(sv_1[1]), "=f"(sv_1[2]), "=f"(sv_1[3]), "=f"(sv_1[4]), "=f"(sv_1[5]), "=f"(sv_1[6]), "=f"(sv_1[7]), "=f"(sv_1[8]), "=f"(sv_1[9]), "=f"(sv_1[10]), "=f"(sv_1[11]), "=f"(sv_1[12]), "=f"(sv_1[13]), "=f"(sv_1[14]), "=f"(sv_1[15]), "=f"(sv_1[16]), "=f"(sv_1[17]), "=f"(sv_1[18]), "=f"(sv_1[19]), "=f"(sv_1[20]), "=f"(sv_1[21]), "=f"(sv_1[22]), "=f"(sv_1[23]), "=f"(sv_1[24]), "=f"(sv_1[25]), "=f"(sv_1[26]), "=f"(sv_1[27]), "=f"(sv_1[28]), "=f"(sv_1[29]), "=f"(sv_1[30]), "=f"(sv_1[31])
                        : "r"(s_base_1));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    if (local_tail_1 < 32) {
                        uint32_t _thresh_mask_0_1;
                        {
                            int _lim_1 = local_tail_1;
                            if (_lim_1 <= 0) { _thresh_mask_0_1 = 0u; }
                            else if (_lim_1 >= 32) { _thresh_mask_0_1 = 0xFFFFFFFFu; }
                            else {
                                asm volatile("{"
                                    ".reg .u32 t;\n\t"
                                    "shl.b32 t, 1, %1;\n\t"
                                    "add.u32 %0, t, -1;\n\t"
                                    "}" : "=r"(_thresh_mask_0_1) : "r"(_lim_1));
                            }
                        }
                        if (!(_thresh_mask_0_1 & (1u << 0))) sv_1[0] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 1))) sv_1[1] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 2))) sv_1[2] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 3))) sv_1[3] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 4))) sv_1[4] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 5))) sv_1[5] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 6))) sv_1[6] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 7))) sv_1[7] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 8))) sv_1[8] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 9))) sv_1[9] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 10))) sv_1[10] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 11))) sv_1[11] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 12))) sv_1[12] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 13))) sv_1[13] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 14))) sv_1[14] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 15))) sv_1[15] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 16))) sv_1[16] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 17))) sv_1[17] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 18))) sv_1[18] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 19))) sv_1[19] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 20))) sv_1[20] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 21))) sv_1[21] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 22))) sv_1[22] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 23))) sv_1[23] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 24))) sv_1[24] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 25))) sv_1[25] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 26))) sv_1[26] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 27))) sv_1[27] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 28))) sv_1[28] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 29))) sv_1[29] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 30))) sv_1[30] = -CUDART_INF_F;
                        if (!(_thresh_mask_0_1 & (1u << 31))) sv_1[31] = -CUDART_INF_F;
                    }
                    float _max3_4_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_4_1) : "f"(sv_1[0]), "f"(sv_1[1]), "f"(sv_1[2]));
                    float _max3_5_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_5_1) : "f"(sv_1[3]), "f"(sv_1[4]), "f"(sv_1[5]));
                    float _max3_6_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_6_1) : "f"(sv_1[6]), "f"(sv_1[7]), "f"(sv_1[8]));
                    float _max3_3_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_3_1) : "f"(_max3_4_1), "f"(_max3_5_1), "f"(_max3_6_1));
                    float _max3_8_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_8_1) : "f"(sv_1[9]), "f"(sv_1[10]), "f"(sv_1[11]));
                    float _max3_9_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_9_1) : "f"(sv_1[12]), "f"(sv_1[13]), "f"(sv_1[14]));
                    float _max3_10_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_10_1) : "f"(sv_1[15]), "f"(sv_1[16]), "f"(sv_1[17]));
                    float _max3_7_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_7_1) : "f"(_max3_8_1), "f"(_max3_9_1), "f"(_max3_10_1));
                    float _max3_12_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_12_1) : "f"(sv_1[18]), "f"(sv_1[19]), "f"(sv_1[20]));
                    float _max3_13_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_13_1) : "f"(sv_1[21]), "f"(sv_1[22]), "f"(sv_1[23]));
                    float _max3_14_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_14_1) : "f"(sv_1[24]), "f"(sv_1[25]), "f"(sv_1[26]));
                    float _max3_11_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_11_1) : "f"(_max3_12_1), "f"(_max3_13_1), "f"(_max3_14_1));
                    float _max3_2_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_2_1) : "f"(_max3_3_1), "f"(_max3_7_1), "f"(_max3_11_1));
                    float _max3_15_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_15_1) : "f"(sv_1[27]), "f"(sv_1[28]), "f"(sv_1[29]));
                    float local_max_1;
                    asm("max.f32 %0, %1, %2;" : "=f"(local_max_1) : "f"(_max3_2_1), "f"(max_noftz(_max3_15_1, max_noftz(sv_1[30], sv_1[31]))));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(s_empty_addr + ((int)((unsigned int)(correction_tiles + tile_1) % 2)) * 8), "r"(0) : "memory");
                    }
                    smem_stats_max[phase_1 * 256 + n_half_1 * 128 + 64 + my_row_1] = local_max_1;
                    if (warp % 2 == 0) {
                        asm volatile("barrier.sync 6, 128;" ::: "memory");
                    } else {
                        asm volatile("barrier.sync 7, 128;" ::: "memory");
                    }
                    float mx_s = smem_stats_max[phase_1 * 256 + n_half_1 * 128 + my_row_1];
                    float mx_s2_1 = smem_stats_max[phase_1 * 256 + (1 - n_half_1) * 128 + my_row_1];
                    float mx_c2_1 = smem_stats_max[phase_1 * 256 + (1 - n_half_1) * 128 + 64 + my_row_1];
                    float new_max_1;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                    #endif
                    asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(new_max_1) : "f"(local_max_1), "f"(mx_s), "f"(mx_s2_1));
                    new_max_1 = max_noftz(new_max_1, mx_c2_1);
                    new_max_1 = max_noftz(new_max_1, row_max_val_1);
                    float lazy_delta_1 = softmax_scale_log2 * (row_max_val_1 - new_max_1);
                    new_max_1 = ((lazy_delta_1 < -8.0f) ? new_max_1 : row_max_val_1);
                    float delta_1 = softmax_scale_log2 * (row_max_val_1 - new_max_1);
                    float exp_delta_1 = approx_exp2(delta_1);
                    acc_scale_1 = ((row_max_val_1 > -CUDART_INF_F) ? exp_delta_1 : 1.0f);
                    row_max_val_1 = new_max_1;
                    int any_rescale = __any_sync(0xFFFFFFFF, acc_scale_1 < 1.0f);
                    if (tile_1 > 0) {
                        int _stage_o_full = (int)((unsigned int)(correction_tiles + tile_1 - 1) % 2);
                        int _parity_o_full = (int)((unsigned int)(correction_tiles + tile_1 - 1) / 2 % 2);
                        mbarrier_wait(o_full_addr + (_stage_o_full) * 8, _parity_o_full);
                        if (any_rescale != 0) {
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            #pragma unroll
                            for (int vs_local = 0; vs_local < 2; vs_local++) {
                                int o_base = taddr + 256 + (unsigned int)(vs_local * 128) + (unsigned int)corr_row_1;
                                #pragma unroll
                                for (int oc = 0; oc < 2; oc++) {
                                    alignas(8) float _tmem_load_2[32];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                        : "=f"(_tmem_load_2[0]), "=f"(_tmem_load_2[1]), "=f"(_tmem_load_2[2]), "=f"(_tmem_load_2[3]), "=f"(_tmem_load_2[4]), "=f"(_tmem_load_2[5]), "=f"(_tmem_load_2[6]), "=f"(_tmem_load_2[7]), "=f"(_tmem_load_2[8]), "=f"(_tmem_load_2[9]), "=f"(_tmem_load_2[10]), "=f"(_tmem_load_2[11]), "=f"(_tmem_load_2[12]), "=f"(_tmem_load_2[13]), "=f"(_tmem_load_2[14]), "=f"(_tmem_load_2[15]), "=f"(_tmem_load_2[16]), "=f"(_tmem_load_2[17]), "=f"(_tmem_load_2[18]), "=f"(_tmem_load_2[19]), "=f"(_tmem_load_2[20]), "=f"(_tmem_load_2[21]), "=f"(_tmem_load_2[22]), "=f"(_tmem_load_2[23]), "=f"(_tmem_load_2[24]), "=f"(_tmem_load_2[25]), "=f"(_tmem_load_2[26]), "=f"(_tmem_load_2[27]), "=f"(_tmem_load_2[28]), "=f"(_tmem_load_2[29]), "=f"(_tmem_load_2[30]), "=f"(_tmem_load_2[31])
                                        : "r"(o_base + oc * 64));
                                    alignas(8) float _tmem_load_3[32];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                        : "=f"(_tmem_load_3[0]), "=f"(_tmem_load_3[1]), "=f"(_tmem_load_3[2]), "=f"(_tmem_load_3[3]), "=f"(_tmem_load_3[4]), "=f"(_tmem_load_3[5]), "=f"(_tmem_load_3[6]), "=f"(_tmem_load_3[7]), "=f"(_tmem_load_3[8]), "=f"(_tmem_load_3[9]), "=f"(_tmem_load_3[10]), "=f"(_tmem_load_3[11]), "=f"(_tmem_load_3[12]), "=f"(_tmem_load_3[13]), "=f"(_tmem_load_3[14]), "=f"(_tmem_load_3[15]), "=f"(_tmem_load_3[16]), "=f"(_tmem_load_3[17]), "=f"(_tmem_load_3[18]), "=f"(_tmem_load_3[19]), "=f"(_tmem_load_3[20]), "=f"(_tmem_load_3[21]), "=f"(_tmem_load_3[22]), "=f"(_tmem_load_3[23]), "=f"(_tmem_load_3[24]), "=f"(_tmem_load_3[25]), "=f"(_tmem_load_3[26]), "=f"(_tmem_load_3[27]), "=f"(_tmem_load_3[28]), "=f"(_tmem_load_3[29]), "=f"(_tmem_load_3[30]), "=f"(_tmem_load_3[31])
                                        : "r"(o_base + oc * 64 + 32));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                                    const float2 _scale2_16 = {acc_scale_1, acc_scale_1};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 16; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_2)[_ls], _scale2_16);
                                    const float2 _scale2_17 = {acc_scale_1, acc_scale_1};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 16; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_3)[_ls], _scale2_17);
                                    tmem_st_x32_f32(o_base + oc * 64, _tmem_load_2);
                                    tmem_st_x32_f32(o_base + oc * 64 + 32, _tmem_load_3);
                                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                                }
                            }
                            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                        }
                    }
                    float safe_max_1 = ((new_max_1 == -CUDART_INF_F) ? 0.0f : new_max_1);
                    float max_scaled_1 = safe_max_1 * softmax_scale_log2;
                    float neg_max_scaled_1 = -max_scaled_1;
                    const float2 _fma_b2_18 = {softmax_scale_log2, softmax_scale_log2};
                    const float2 _fma_c2_19 = {neg_max_scaled_1, neg_max_scaled_1};
                    float2 _fma_pair_20 = fma_f32x2(make_float2(sv_1[0], sv_1[1]), _fma_b2_18, _fma_c2_19);
                    sv_1[0] = _fma_pair_20.x;
                    sv_1[1] = _fma_pair_20.y;
                    float2 _fma_pair_21 = fma_f32x2(make_float2(sv_1[2], sv_1[3]), _fma_b2_18, _fma_c2_19);
                    sv_1[2] = _fma_pair_21.x;
                    sv_1[3] = _fma_pair_21.y;
                    float2 _fma_pair_22 = fma_f32x2(make_float2(sv_1[4], sv_1[5]), _fma_b2_18, _fma_c2_19);
                    sv_1[4] = _fma_pair_22.x;
                    sv_1[5] = _fma_pair_22.y;
                    float2 _fma_pair_23 = fma_f32x2(make_float2(sv_1[6], sv_1[7]), _fma_b2_18, _fma_c2_19);
                    sv_1[6] = _fma_pair_23.x;
                    sv_1[7] = _fma_pair_23.y;
                    float2 _fma_pair_24 = fma_f32x2(make_float2(sv_1[8], sv_1[9]), _fma_b2_18, _fma_c2_19);
                    sv_1[8] = _fma_pair_24.x;
                    sv_1[9] = _fma_pair_24.y;
                    float2 _fma_pair_25 = fma_f32x2(make_float2(sv_1[10], sv_1[11]), _fma_b2_18, _fma_c2_19);
                    sv_1[10] = _fma_pair_25.x;
                    sv_1[11] = _fma_pair_25.y;
                    float2 _fma_pair_26 = fma_f32x2(make_float2(sv_1[12], sv_1[13]), _fma_b2_18, _fma_c2_19);
                    sv_1[12] = _fma_pair_26.x;
                    sv_1[13] = _fma_pair_26.y;
                    float2 _fma_pair_27 = fma_f32x2(make_float2(sv_1[14], sv_1[15]), _fma_b2_18, _fma_c2_19);
                    sv_1[14] = _fma_pair_27.x;
                    sv_1[15] = _fma_pair_27.y;
                    float2 _fma_pair_28 = fma_f32x2(make_float2(sv_1[16], sv_1[17]), _fma_b2_18, _fma_c2_19);
                    sv_1[16] = _fma_pair_28.x;
                    sv_1[17] = _fma_pair_28.y;
                    float2 _fma_pair_29 = fma_f32x2(make_float2(sv_1[18], sv_1[19]), _fma_b2_18, _fma_c2_19);
                    sv_1[18] = _fma_pair_29.x;
                    sv_1[19] = _fma_pair_29.y;
                    float2 _fma_pair_30 = fma_f32x2(make_float2(sv_1[20], sv_1[21]), _fma_b2_18, _fma_c2_19);
                    sv_1[20] = _fma_pair_30.x;
                    sv_1[21] = _fma_pair_30.y;
                    float2 _fma_pair_31 = fma_f32x2(make_float2(sv_1[22], sv_1[23]), _fma_b2_18, _fma_c2_19);
                    sv_1[22] = _fma_pair_31.x;
                    sv_1[23] = _fma_pair_31.y;
                    float2 _fma_pair_32 = fma_f32x2(make_float2(sv_1[24], sv_1[25]), _fma_b2_18, _fma_c2_19);
                    sv_1[24] = _fma_pair_32.x;
                    sv_1[25] = _fma_pair_32.y;
                    float2 _fma_pair_33 = fma_f32x2(make_float2(sv_1[26], sv_1[27]), _fma_b2_18, _fma_c2_19);
                    sv_1[26] = _fma_pair_33.x;
                    sv_1[27] = _fma_pair_33.y;
                    float2 _fma_pair_34 = fma_f32x2(make_float2(sv_1[28], sv_1[29]), _fma_b2_18, _fma_c2_19);
                    sv_1[28] = _fma_pair_34.x;
                    sv_1[29] = _fma_pair_34.y;
                    float2 _fma_pair_35 = fma_f32x2(make_float2(sv_1[30], sv_1[31]), _fma_b2_18, _fma_c2_19);
                    sv_1[30] = _fma_pair_35.x;
                    sv_1[31] = _fma_pair_35.y;
                    #pragma unroll
                    for (int _le = 0; _le < 24; _le++) {
                        sv_1[_le] = approx_exp2(sv_1[_le]);
                    }
                    float2 _exp2_pair_36 = ex2_emulation_f32x2_value(make_float2(sv_1[24], sv_1[25]));
                    sv_1[24] = _exp2_pair_36.x;
                    sv_1[25] = _exp2_pair_36.y;
                    float2 _exp2_pair_37 = ex2_emulation_f32x2_value(make_float2(sv_1[26], sv_1[27]));
                    sv_1[26] = _exp2_pair_37.x;
                    sv_1[27] = _exp2_pair_37.y;
                    float2 _exp2_pair_38 = ex2_emulation_f32x2_value(make_float2(sv_1[28], sv_1[29]));
                    sv_1[28] = _exp2_pair_38.x;
                    sv_1[29] = _exp2_pair_38.y;
                    float2 _exp2_pair_39 = ex2_emulation_f32x2_value(make_float2(sv_1[30], sv_1[31]));
                    sv_1[30] = _exp2_pair_39.x;
                    sv_1[31] = _exp2_pair_39.y;
                    float local_sum_1 = sv_1[0] + sv_1[4] + sv_1[8] + sv_1[12] + sv_1[16] + sv_1[20] + sv_1[24] + sv_1[28] + (sv_1[1] + sv_1[5] + sv_1[9] + sv_1[13] + sv_1[17] + sv_1[21] + sv_1[25] + sv_1[29]) + (sv_1[2] + sv_1[6] + sv_1[10] + sv_1[14] + sv_1[18] + sv_1[22] + sv_1[26] + sv_1[30] + (sv_1[3] + sv_1[7] + sv_1[11] + sv_1[15] + sv_1[19] + sv_1[23] + sv_1[27] + sv_1[31]));
                    row_sum_val_1 = __fmaf_rn(row_sum_val_1, acc_scale_1, local_sum_1);
                    alignas(8) unsigned int p_pack_1[8];
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[0]), "f"(sv_1[1]),
                                               "f"(sv_1[2]), "f"(sv_1[3]));
                        p_pack_1[0] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[4]), "f"(sv_1[5]),
                                               "f"(sv_1[6]), "f"(sv_1[7]));
                        p_pack_1[1] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[8]), "f"(sv_1[9]),
                                               "f"(sv_1[10]), "f"(sv_1[11]));
                        p_pack_1[2] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[12]), "f"(sv_1[13]),
                                               "f"(sv_1[14]), "f"(sv_1[15]));
                        p_pack_1[3] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[16]), "f"(sv_1[17]),
                                               "f"(sv_1[18]), "f"(sv_1[19]));
                        p_pack_1[4] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[20]), "f"(sv_1[21]),
                                               "f"(sv_1[22]), "f"(sv_1[23]));
                        p_pack_1[5] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[24]), "f"(sv_1[25]),
                                               "f"(sv_1[26]), "f"(sv_1[27]));
                        p_pack_1[6] = _packed;
                    }
                    {
                        uint32_t _packed;
                        asm volatile("{\n\t"
                            ".reg .b16 _lo;\n\t"
                            ".reg .b16 _hi;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                            "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                            "mov.b32 %0, {_lo, _hi};\n\t"
                            "}"
                            : "=r"(_packed) : "f"(sv_1[28]), "f"(sv_1[29]),
                                               "f"(sv_1[30]), "f"(sv_1[31]));
                        p_pack_1[7] = _packed;
                    }
                    int _stage_p_empty_1 = (int)((unsigned int)(correction_tiles + tile_1) % 2);
                    int _parity_p_empty_1 = (int)((unsigned int)(correction_tiles + tile_1) / 2 % 2) ^ 1;
                    mbarrier_wait(p_empty_addr + (_stage_p_empty_1) * 8, _parity_p_empty_1);
                    #pragma unroll
                    for (int px_c_1 = 0; px_c_1 < 2; px_c_1++) {
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_p_addr + (unsigned int)(phase_1 * 8192) + (unsigned int)(my_row_1 * 128 + (n_half_1 * 64 + 32 + px_c_1 * 16) ^ (my_row_1 * 128 + (n_half_1 * 64 + 32 + px_c_1 * 16) >> 7 & 7) << 4))), "r"(p_pack_1[4 * px_c_1]), "r"(p_pack_1[4 * px_c_1 + 1]), "r"(p_pack_1[4 * px_c_1 + 2]), "r"(p_pack_1[4 * px_c_1 + 3]) : "memory");
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    __syncwarp();
                    if (elect_sync()) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(p_full_addr + ((int)((unsigned int)(correction_tiles + tile_1) % 2)) * 8), "r"(0) : "memory");
                    }
                }
                if (my_n_tiles_1 == 0) {
                    alignas(8) float zero_o[32];
                    #pragma unroll
                    for (int zero_i = 0; zero_i < 32; zero_i++) {
                        zero_o[zero_i] = 0.0f;
                    }
                    #pragma unroll
                    for (int zero_col = 0; zero_col < 256; zero_col += 32) {
                        tmem_st_x32_f32(taddr + (unsigned int)(256 + zero_col) + (unsigned int)corr_row_1, zero_o);
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                }
                smem_stats_sum[my_row_1 * 4 + n_half_1 * 2 + 1] = row_sum_val_1;
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                mbarrier_arrive(sum_ready_addr);
                mbarrier_wait(o_done_lo_addr, _phase_o_done_lo_0);
                _phase_o_done_lo_0 ^= 1;
                mbarrier_wait(sum_ready_addr, _phase_sum_ready_0_1);
                _phase_sum_ready_0_1 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;");
                float fs0_1 = smem_stats_sum[my_row_1 * 4];
                float fs1_1 = smem_stats_sum[my_row_1 * 4 + 1];
                float fs2_1 = smem_stats_sum[my_row_1 * 4 + 2];
                float fs3_1 = smem_stats_sum[my_row_1 * 4 + 3];
                float total_sum_1 = fs0_1 + fs1_1 + (fs2_1 + fs3_1);
                float final_row_max = smem_stats_sum[256 + my_row_1];
                float safe_sum_1 = ((total_sum_1 > 0.0f) ? total_sum_1 : 1.0f);
                float output_scale_1 = approx_rcp(safe_sum_1);
                int head_idx = cta_rank * 64 + my_row_1;
                if (n_half_1 == 0) {
                    int stat_off = (unit_row_1 * 128 + head_idx) * 2;
                    float row_max_scaled = final_row_max * softmax_scale_log2;
                    float stored_max = ((final_row_max == -CUDART_INF_F) ? -CUDART_INF_F : row_max_scaled);
                    alignas(8) float packed_stats[2];
                    packed_stats[0] = stored_max;
                    packed_stats[1] = total_sum_1;
                    {
                        float2 _v2 = make_float2(packed_stats[0 + 0], packed_stats[0 + 1]);
                        *reinterpret_cast<float2*>((partial_stats + stat_off) + 0) = _v2;
                    }
                    float _log2_40;
                    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_40) : "f"(total_sum_1));
                    float direct_lse = ((total_sum_1 > 0.0f) ? stored_max + _log2_40 : -CUDART_INF_F);
                    LSE[unit_row_1 * 128 + head_idx] = direct_lse;
                }
                int epi_base_w_1 = warp * 512;
                int epi_wbase_1 = warp * 2048 + lane * 64;
                int epi_wkey_1 = lane >> 1 & 3;
                int epi_rq_1 = lane >> 2;
                int epi_s_1 = lane & 3;
                int o_base_epi_1 = taddr + 256 + 0 + (unsigned int)corr_row_1;
                alignas(8) float _tmem_load_0_1[64];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_0_1[0]), "=f"(_tmem_load_0_1[1]), "=f"(_tmem_load_0_1[2]), "=f"(_tmem_load_0_1[3]), "=f"(_tmem_load_0_1[4]), "=f"(_tmem_load_0_1[5]), "=f"(_tmem_load_0_1[6]), "=f"(_tmem_load_0_1[7]), "=f"(_tmem_load_0_1[8]), "=f"(_tmem_load_0_1[9]), "=f"(_tmem_load_0_1[10]), "=f"(_tmem_load_0_1[11]), "=f"(_tmem_load_0_1[12]), "=f"(_tmem_load_0_1[13]), "=f"(_tmem_load_0_1[14]), "=f"(_tmem_load_0_1[15]), "=f"(_tmem_load_0_1[16]), "=f"(_tmem_load_0_1[17]), "=f"(_tmem_load_0_1[18]), "=f"(_tmem_load_0_1[19]), "=f"(_tmem_load_0_1[20]), "=f"(_tmem_load_0_1[21]), "=f"(_tmem_load_0_1[22]), "=f"(_tmem_load_0_1[23]), "=f"(_tmem_load_0_1[24]), "=f"(_tmem_load_0_1[25]), "=f"(_tmem_load_0_1[26]), "=f"(_tmem_load_0_1[27]), "=f"(_tmem_load_0_1[28]), "=f"(_tmem_load_0_1[29]), "=f"(_tmem_load_0_1[30]), "=f"(_tmem_load_0_1[31])
                    : "r"(o_base_epi_1));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_0_1[32]), "=f"(_tmem_load_0_1[33]), "=f"(_tmem_load_0_1[34]), "=f"(_tmem_load_0_1[35]), "=f"(_tmem_load_0_1[36]), "=f"(_tmem_load_0_1[37]), "=f"(_tmem_load_0_1[38]), "=f"(_tmem_load_0_1[39]), "=f"(_tmem_load_0_1[40]), "=f"(_tmem_load_0_1[41]), "=f"(_tmem_load_0_1[42]), "=f"(_tmem_load_0_1[43]), "=f"(_tmem_load_0_1[44]), "=f"(_tmem_load_0_1[45]), "=f"(_tmem_load_0_1[46]), "=f"(_tmem_load_0_1[47]), "=f"(_tmem_load_0_1[48]), "=f"(_tmem_load_0_1[49]), "=f"(_tmem_load_0_1[50]), "=f"(_tmem_load_0_1[51]), "=f"(_tmem_load_0_1[52]), "=f"(_tmem_load_0_1[53]), "=f"(_tmem_load_0_1[54]), "=f"(_tmem_load_0_1[55]), "=f"(_tmem_load_0_1[56]), "=f"(_tmem_load_0_1[57]), "=f"(_tmem_load_0_1[58]), "=f"(_tmem_load_0_1[59]), "=f"(_tmem_load_0_1[60]), "=f"(_tmem_load_0_1[61]), "=f"(_tmem_load_0_1[62]), "=f"(_tmem_load_0_1[63])
                    : "r"(o_base_epi_1 + 32));
                alignas(8) float _tmem_load_1_1[64];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_1_1[0]), "=f"(_tmem_load_1_1[1]), "=f"(_tmem_load_1_1[2]), "=f"(_tmem_load_1_1[3]), "=f"(_tmem_load_1_1[4]), "=f"(_tmem_load_1_1[5]), "=f"(_tmem_load_1_1[6]), "=f"(_tmem_load_1_1[7]), "=f"(_tmem_load_1_1[8]), "=f"(_tmem_load_1_1[9]), "=f"(_tmem_load_1_1[10]), "=f"(_tmem_load_1_1[11]), "=f"(_tmem_load_1_1[12]), "=f"(_tmem_load_1_1[13]), "=f"(_tmem_load_1_1[14]), "=f"(_tmem_load_1_1[15]), "=f"(_tmem_load_1_1[16]), "=f"(_tmem_load_1_1[17]), "=f"(_tmem_load_1_1[18]), "=f"(_tmem_load_1_1[19]), "=f"(_tmem_load_1_1[20]), "=f"(_tmem_load_1_1[21]), "=f"(_tmem_load_1_1[22]), "=f"(_tmem_load_1_1[23]), "=f"(_tmem_load_1_1[24]), "=f"(_tmem_load_1_1[25]), "=f"(_tmem_load_1_1[26]), "=f"(_tmem_load_1_1[27]), "=f"(_tmem_load_1_1[28]), "=f"(_tmem_load_1_1[29]), "=f"(_tmem_load_1_1[30]), "=f"(_tmem_load_1_1[31])
                    : "r"(o_base_epi_1 + 64));
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(_tmem_load_1_1[32]), "=f"(_tmem_load_1_1[33]), "=f"(_tmem_load_1_1[34]), "=f"(_tmem_load_1_1[35]), "=f"(_tmem_load_1_1[36]), "=f"(_tmem_load_1_1[37]), "=f"(_tmem_load_1_1[38]), "=f"(_tmem_load_1_1[39]), "=f"(_tmem_load_1_1[40]), "=f"(_tmem_load_1_1[41]), "=f"(_tmem_load_1_1[42]), "=f"(_tmem_load_1_1[43]), "=f"(_tmem_load_1_1[44]), "=f"(_tmem_load_1_1[45]), "=f"(_tmem_load_1_1[46]), "=f"(_tmem_load_1_1[47]), "=f"(_tmem_load_1_1[48]), "=f"(_tmem_load_1_1[49]), "=f"(_tmem_load_1_1[50]), "=f"(_tmem_load_1_1[51]), "=f"(_tmem_load_1_1[52]), "=f"(_tmem_load_1_1[53]), "=f"(_tmem_load_1_1[54]), "=f"(_tmem_load_1_1[55]), "=f"(_tmem_load_1_1[56]), "=f"(_tmem_load_1_1[57]), "=f"(_tmem_load_1_1[58]), "=f"(_tmem_load_1_1[59]), "=f"(_tmem_load_1_1[60]), "=f"(_tmem_load_1_1[61]), "=f"(_tmem_load_1_1[62]), "=f"(_tmem_load_1_1[63])
                    : "r"(o_base_epi_1 + 96));
                float final_scale_1 = output_scale_1 * bmm2_scale;
                alignas(8) unsigned int packed_epi_4[16];
                const float2 _scale2_41 = {final_scale_1, final_scale_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_0_1 + 0))[_ls], _scale2_41);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_0_1[_lp*2 + 0], _tmem_load_0_1[_lp*2+1 + 0]));
                    packed_epi_4[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_4 = 0; j_4 < 16; j_4 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase_1 + (epi_wkey_1 ^ j_4 / 4) * 16)), "r"(packed_epi_4[j_4]), "r"(packed_epi_4[j_4 + 1]), "r"(packed_epi_4[j_4 + 2]), "r"(packed_epi_4[j_4 + 3]) : "memory");
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                #pragma unroll
                for (int i_4 = 0; i_4 < 4; i_4++) {
                    int epi_r_4 = i_4 * 8 + epi_rq_1;
                    alignas(8) unsigned int smem_regs_4[4];
                    #pragma unroll
                    for (int _lr_4 = 0; _lr_4 < 4; _lr_4++) {
                        smem_regs_4[_lr_4] = smem_epi[epi_base_w_1 + epi_r_4 * 16 + (epi_s_1 ^ epi_r_4 >> 1 & 3) * 4 + _lr_4];
                    }
                    int epi_head_4 = cta_rank * 64 + tmem_row_base_1 + epi_r_4;
                    int epi_col_4 = epi_s_1 * 8;
                    reinterpret_cast<int4*>(O + ((unit_row_1 * 128 + epi_head_4) * 512 + n_half_1 * 128 + epi_col_4))[0] = reinterpret_cast<int4*>(smem_regs_4)[0];
                }
                __syncwarp();
                alignas(8) unsigned int packed_epi_5[16];
                const float2 _scale2_42 = {final_scale_1, final_scale_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_0_1 + 32))[_ls], _scale2_42);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_0_1[_lp*2 + 32], _tmem_load_0_1[_lp*2+1 + 32]));
                    packed_epi_5[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_5 = 0; j_5 < 16; j_5 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase_1 + (epi_wkey_1 ^ j_5 / 4) * 16)), "r"(packed_epi_5[j_5]), "r"(packed_epi_5[j_5 + 1]), "r"(packed_epi_5[j_5 + 2]), "r"(packed_epi_5[j_5 + 3]) : "memory");
                }
                __syncwarp();
                #pragma unroll
                for (int i_5 = 0; i_5 < 4; i_5++) {
                    int epi_r_5 = i_5 * 8 + epi_rq_1;
                    alignas(8) unsigned int smem_regs_5[4];
                    #pragma unroll
                    for (int _lr_5 = 0; _lr_5 < 4; _lr_5++) {
                        smem_regs_5[_lr_5] = smem_epi[epi_base_w_1 + epi_r_5 * 16 + (epi_s_1 ^ epi_r_5 >> 1 & 3) * 4 + _lr_5];
                    }
                    int epi_head_5 = cta_rank * 64 + tmem_row_base_1 + epi_r_5;
                    int epi_col_5 = 32 + epi_s_1 * 8;
                    reinterpret_cast<int4*>(O + ((unit_row_1 * 128 + epi_head_5) * 512 + n_half_1 * 128 + epi_col_5))[0] = reinterpret_cast<int4*>(smem_regs_5)[0];
                }
                __syncwarp();
                alignas(8) unsigned int packed_epi_6[16];
                const float2 _scale2_43 = {final_scale_1, final_scale_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_1_1 + 0))[_ls], _scale2_43);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_1_1[_lp*2 + 0], _tmem_load_1_1[_lp*2+1 + 0]));
                    packed_epi_6[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_6 = 0; j_6 < 16; j_6 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase_1 + (epi_wkey_1 ^ j_6 / 4) * 16)), "r"(packed_epi_6[j_6]), "r"(packed_epi_6[j_6 + 1]), "r"(packed_epi_6[j_6 + 2]), "r"(packed_epi_6[j_6 + 3]) : "memory");
                }
                __syncwarp();
                #pragma unroll
                for (int i_6 = 0; i_6 < 4; i_6++) {
                    int epi_r_6 = i_6 * 8 + epi_rq_1;
                    alignas(8) unsigned int smem_regs_6[4];
                    #pragma unroll
                    for (int _lr_6 = 0; _lr_6 < 4; _lr_6++) {
                        smem_regs_6[_lr_6] = smem_epi[epi_base_w_1 + epi_r_6 * 16 + (epi_s_1 ^ epi_r_6 >> 1 & 3) * 4 + _lr_6];
                    }
                    int epi_head_6 = cta_rank * 64 + tmem_row_base_1 + epi_r_6;
                    int epi_col_6 = 64 + epi_s_1 * 8;
                    reinterpret_cast<int4*>(O + ((unit_row_1 * 128 + epi_head_6) * 512 + n_half_1 * 128 + epi_col_6))[0] = reinterpret_cast<int4*>(smem_regs_6)[0];
                }
                __syncwarp();
                alignas(8) unsigned int packed_epi_7[16];
                const float2 _scale2_44 = {final_scale_1, final_scale_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>((_tmem_load_1_1 + 32))[_ls], _scale2_44);
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_1_1[_lp*2 + 32], _tmem_load_1_1[_lp*2+1 + 32]));
                    packed_epi_7[_lp] = *(uint32_t*)&_bf2;
                }
                #pragma unroll
                for (int j_7 = 0; j_7 < 16; j_7 += 4) {
                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(smem_epi_addr + (unsigned int)(epi_wbase_1 + (epi_wkey_1 ^ j_7 / 4) * 16)), "r"(packed_epi_7[j_7]), "r"(packed_epi_7[j_7 + 1]), "r"(packed_epi_7[j_7 + 2]), "r"(packed_epi_7[j_7 + 3]) : "memory");
                }
                __syncwarp();
                #pragma unroll
                for (int i_7 = 0; i_7 < 4; i_7++) {
                    int epi_r_7 = i_7 * 8 + epi_rq_1;
                    alignas(8) unsigned int smem_regs_7[4];
                    #pragma unroll
                    for (int _lr_7 = 0; _lr_7 < 4; _lr_7++) {
                        smem_regs_7[_lr_7] = smem_epi[epi_base_w_1 + epi_r_7 * 16 + (epi_s_1 ^ epi_r_7 >> 1 & 3) * 4 + _lr_7];
                    }
                    int epi_head_7 = cta_rank * 64 + tmem_row_base_1 + epi_r_7;
                    int epi_col_7 = 96 + epi_s_1 * 8;
                    reinterpret_cast<int4*>(O + ((unit_row_1 * 128 + epi_head_7) * 512 + n_half_1 * 128 + epi_col_7))[0] = reinterpret_cast<int4*>(smem_regs_7)[0];
                }
                __syncwarp();
                asm volatile("tcgen05.fence::after_thread_sync;");
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                mbarrier_arrive(partial_results_ready_addr);
                mbarrier_wait(partial_results_ready_addr, _phase_partial_results_ready_0_1);
                _phase_partial_results_ready_0_1 ^= 1;
                correction_tiles += my_n_tiles_1;
                if (my_n_tiles_1 > 0) {
                    int _stage_o_full_1 = (int)((unsigned int)(correction_tiles - 1) % 2);
                    int _parity_o_full_1 = (int)((unsigned int)(correction_tiles - 1) / 2 % 2);
                    mbarrier_wait(o_full_addr + (_stage_o_full_1) * 8, _parity_o_full_1);
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(o_empty_addr), "r"(0) : "memory");
                }
                mbarrier_wait(work_full_addr + (correction_work_stage) * 8, _phase_work_full_1);
                uint32_t clc_valid_1 = 0;
                uint32_t _clc_x_1;
                uint32_t clc_y_1;
                uint32_t _clc_z_1;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(_clc_x_1), "=r"(clc_y_1), "=r"(_clc_z_1), "=r"(clc_valid_1)
                    : "r"(work_response_addr + correction_work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (correction_work_stage) * 8), "r"(0) : "memory");
                correction_work_stage += 1;
                if (correction_work_stage == 2) { correction_work_stage = 0; _phase_work_full_1 ^= 1; }
                if (clc_valid_1 == 0) {
                    break;
                }
                unit_row_1 = (int)clc_y_1;
            }
            asm volatile("barrier.sync 13, 160;" ::: "memory");
            unsigned int _phase_tmem_dealloc_peer_0 = 0;
            if (warp == 4) {
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(tmem_dealloc_peer_addr), "r"(cta_rank ^ 1) : "memory");
                mbarrier_wait(tmem_dealloc_peer_addr, _phase_tmem_dealloc_peer_0);
                _phase_tmem_dealloc_peer_0 ^= 1;
                asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
            }
        }
    }
    // ---- Role: mma_warp ----
    if (warp == 8) {
        { // mma_warp_main
            unsigned int mma_k_stage = 0;
            unsigned int mma_v_stage = 0;
            unsigned int mma_work_stage = 0;
            int mma_tiles = 0;
            unsigned int _phase_tmem_epoch_ready_0 = 0;
            mbarrier_wait(tmem_epoch_ready_addr, _phase_tmem_epoch_ready_0);
            _phase_tmem_epoch_ready_0 ^= 1;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int unit_row_2 = blockIdx.y;
            unsigned int _phase_q_full_0 = 0;
            unsigned int _phase_q_pair_ready_0 = 0;
            unsigned int _phase_k_full = 0;
            unsigned int _phase_o_empty_0 = 1;
            unsigned int _phase_v_full = 0;
            unsigned int _phase_work_full_2 = 0;
            #pragma unroll 1
            for (int _unit_2 = 0; _unit_2 < num_queries; _unit_2++) {
                int ukeys_raw_2 = seq_lens_kv[unit_row_2 / q_len] - q_len + unit_row_2 % q_len + 1;
                int ukeys_2 = ((ukeys_raw_2 > 0) ? ukeys_raw_2 : 0);
                int my_n_tiles_2 = (ukeys_2 + 128 - 1) / 128;
                mbarrier_wait(q_full_addr, _phase_q_full_0);
                _phase_q_full_0 ^= 1;
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(q_pair_ready_addr), "r"(0) : "memory");
                if (cta_rank == 0) {
                    mbarrier_wait_cluster_hint(q_pair_ready_addr, _phase_q_pair_ready_0, 10000000);
                }
                _phase_q_pair_ready_0 ^= 1;
                int first_pv = 1;
                #pragma unroll 1
                for (int tile_2 = 0; tile_2 < my_n_tiles_2 + 1; tile_2++) {
                    int phase_2 = (mma_tiles + tile_2) % 2;
                    if (my_n_tiles_2 > tile_2) {
                        int score_col = ((phase_2 != 0) ? 128 : 0);
                        if (cta_rank == 0) {
                            int _stage_s_empty = (int)((unsigned int)(mma_tiles + tile_2) % 2);
                            int _parity_s_empty = (int)((unsigned int)(mma_tiles + tile_2) / 2 % 2) ^ 1;
                            mbarrier_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                            mbarrier_wait(k_full_addr + (mma_k_stage) * 8, _phase_k_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int mma_a_lo = (((smem_q_addr) >> 4) & 0x3FFF) + (0) * 2560;
                            int mma_b_lo = (((smem_k_addr) >> 4) & 0x3FFF) + (mma_k_stage) * 2560;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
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
                    :: "r"(mma_a_lo), "r"(mma_b_lo), "r"((tmem_tmem_scratch + (score_col))), "r"(0) : "memory");
                            int mma_a_lo_0 = (((smem_q_addr + 8192) >> 4) & 0x3FFF) + (0) * 2560;
                            int mma_b_lo_0 = (((smem_k_addr + 8192) >> 4) & 0x3FFF) + (mma_k_stage) * 2560;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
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
                    :: "r"(mma_a_lo_0), "r"(mma_b_lo_0), "r"((tmem_tmem_scratch + (score_col))), "r"(1) : "memory");
                            int mma_a_lo_1 = (((smem_q_addr + 16384) >> 4) & 0x3FFF) + (0) * 2560;
                            int mma_b_lo_1 = (((smem_k_addr + 16384) >> 4) & 0x3FFF) + (mma_k_stage) * 2560;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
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
                    :: "r"(mma_a_lo_1), "r"(mma_b_lo_1), "r"((tmem_tmem_scratch + (score_col))), "r"(1) : "memory");
                            int mma_a_lo_2 = (((smem_q_addr + 24576) >> 4) & 0x3FFF) + (0) * 2560;
                            int mma_b_lo_2 = (((smem_k_addr + 24576) >> 4) & 0x3FFF) + (mma_k_stage) * 2560;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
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
                    :: "r"(mma_a_lo_2), "r"(mma_b_lo_2), "r"((tmem_tmem_scratch + (score_col))), "r"(1) : "memory");
                            int _mma_a_lo_4 = (((smem_q_addr + 32768) >> 4) & 0x3FFF) + (0) * 2560;
                            int _mma_b_lo_4 = (((smem_k_addr + 32768) >> 4) & 0x3FFF) + (mma_k_stage) * 2560;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 136314896;\n\t"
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
                    "}\n"
                    :: "r"(_mma_a_lo_4), "r"(_mma_b_lo_4), "r"((tmem_tmem_scratch + (score_col))), "r"(1) : "memory");
                            elect_commit_cg2_multicast(s_full_addr + ((int)((unsigned int)(mma_tiles + tile_2) % 2)) * 8, (uint16_t)(3));
                            elect_commit_cg2_multicast(k_empty_addr + (mma_k_stage) * 8, (uint16_t)(3));
                            if (tile_2 == my_n_tiles_2 - 1) {
                                elect_commit_cg2_multicast(q_empty_addr, (uint16_t)(3));
                            }
                        }
                        mma_k_stage += 1;
                        if (mma_k_stage == 2) { mma_k_stage = 0; _phase_k_full ^= 1; }
                    }
                    if (tile_2 > 1) {
                        if (cta_rank == 0) {
                            if (tile_2 == 2) {
                                mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                            }
                            int _stage_p_full = (int)((unsigned int)(mma_tiles + tile_2) % 2);
                            int _parity_p_full = (int)((unsigned int)(mma_tiles + tile_2) / 2 % 2) ^ 1;
                            mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                            mbarrier_wait(v_full_addr + (mma_v_stage) * 8, _phase_v_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _mma_a_lo_5 = (((smem_p_addr) >> 4) & 0x3FFF) + (phase_2) * 512;
                            int _mma_b_lo_5 = ((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (mma_v_stage) * 2048;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_5), "r"(_mma_b_lo_5), "r"((tmem_tmem_scratch + (256))), "r"(((first_pv) ? 0 : 1)) : "memory");
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _mma_a_lo_6 = (((smem_p_addr) >> 4) & 0x3FFF) + (phase_2) * 512;
                            int _mma_b_lo_6 = ((((smem_v_addr + 16384) >> 4) & 0x3FFF) | 0x4000000) + (mma_v_stage) * 2048;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_6), "r"(_mma_b_lo_6), "r"((tmem_tmem_scratch + (384))), "r"(((first_pv) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(v_empty_addr + (mma_v_stage) * 8, (uint16_t)(3));
                            mma_v_stage += 1;
                            if (mma_v_stage == 2) { mma_v_stage = 0; _phase_v_full ^= 1; }
                            elect_commit_cg2_multicast(p_empty_addr + ((int)((unsigned int)(mma_tiles + tile_2) % 2)) * 8, (uint16_t)(3));
                            elect_commit_cg2_multicast(o_full_addr + ((int)((unsigned int)(mma_tiles + tile_2) % 2)) * 8, (uint16_t)(3));
                        }
                        first_pv = 0;
                    }
                }
                mma_tiles += my_n_tiles_2;
                if (cta_rank == 0) {
                    if (my_n_tiles_2 > 0) {
                        if (my_n_tiles_2 == 1) {
                            mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                        }
                        int last_phase = (mma_tiles - 1) % 2;
                        int _stage_p_full_1 = (int)((unsigned int)(mma_tiles + 1) % 2);
                        int _parity_p_full_1 = (int)((unsigned int)(mma_tiles + 1) / 2 % 2) ^ 1;
                        mbarrier_wait(p_full_addr + (_stage_p_full_1) * 8, _parity_p_full_1);
                        mbarrier_wait(v_full_addr + (mma_v_stage) * 8, _phase_v_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _mma_a_lo_7 = (((smem_p_addr) >> 4) & 0x3FFF) + (last_phase) * 512;
                        int _mma_b_lo_7 = ((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (mma_v_stage) * 2048;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_7), "r"(_mma_b_lo_7), "r"((tmem_tmem_scratch + (256))), "r"(((first_pv) ? 0 : 1)) : "memory");
                        elect_commit_cg2_multicast(o_done_lo_addr, (uint16_t)(3));
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _mma_a_lo_8 = (((smem_p_addr) >> 4) & 0x3FFF) + (last_phase) * 512;
                        int _mma_b_lo_8 = ((((smem_v_addr + 16384) >> 4) & 0x3FFF) | 0x4000000) + (mma_v_stage) * 2048;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x40004040;\n\t"
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 138477584;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_8), "r"(_mma_b_lo_8), "r"((tmem_tmem_scratch + (384))), "r"(((first_pv) ? 0 : 1)) : "memory");
                        elect_commit_cg2_multicast(v_empty_addr + (mma_v_stage) * 8, (uint16_t)(3));
                        mma_v_stage += 1;
                        if (mma_v_stage == 2) { mma_v_stage = 0; _phase_v_full ^= 1; }
                        elect_commit_cg2_multicast(p_empty_addr + ((int)((unsigned int)(mma_tiles + 1) % 2)) * 8, (uint16_t)(3));
                        elect_commit_cg2_multicast(o_full_addr + ((int)((unsigned int)(mma_tiles + 1) % 2)) * 8, (uint16_t)(3));
                    } else {
                        mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                        elect_commit_cg2_multicast(o_done_lo_addr, (uint16_t)(3));
                        elect_commit_cg2_multicast(q_empty_addr, (uint16_t)(3));
                    }
                    elect_commit_cg2_multicast(o_done_hi_addr, (uint16_t)(3));
                    _phase_o_empty_0 ^= 1;
                }
                mbarrier_wait(work_full_addr + (mma_work_stage) * 8, _phase_work_full_2);
                uint32_t clc_valid_2 = 0;
                uint32_t _clc_x_2;
                uint32_t clc_y_2;
                uint32_t _clc_z_2;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(_clc_x_2), "=r"(clc_y_2), "=r"(_clc_z_2), "=r"(clc_valid_2)
                    : "r"(work_response_addr + mma_work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (mma_work_stage) * 8), "r"(0) : "memory");
                mma_work_stage += 1;
                if (mma_work_stage == 2) { mma_work_stage = 0; _phase_work_full_2 ^= 1; }
                if (clc_valid_2 == 0) {
                    break;
                }
                unit_row_2 = (int)clc_y_2;
            }
            if (cta_rank == 0) {
                mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                _phase_o_empty_0 ^= 1;
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.arrive 13, 160;" ::: "memory");
        }
    }
    // ---- Role: sched_warp ----
    if (warp == 10) {
        { // sched_warp_main
            unsigned int _phase_throttle_full = 0;
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_work_full_3 = 0;
            if (cta_rank == 0) {
                unsigned int sched_prod_stage = 0;
                unsigned int sched_cons_stage = 0;
                unsigned int sched_throttle_stage = 0;
                #pragma unroll 1
                for (int _work_iter = 0; _work_iter < num_queries; _work_iter++) {
                    mbarrier_wait(throttle_full_addr + (sched_throttle_stage) * 8, _phase_throttle_full);
                    mbarrier_arrive(throttle_empty_addr + (sched_throttle_stage) * 8);
                    sched_throttle_stage += 1;
                    if (sched_throttle_stage == 2) { sched_throttle_stage = 0; _phase_throttle_full ^= 1; }
                    mbarrier_wait(work_empty_addr + (sched_prod_stage) * 8, _phase_work_empty);
                    if (lane < 2) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (sched_prod_stage) * 8), "r"(lane), "r"((uint32_t)(16)) : "memory");
                    }
                    if (elect_sync()) {
                        asm volatile(
                            "fence.proxy.async.shared::cta;\n\t"
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                                " [%0], [%1];"
                            :: "r"(work_response_addr + sched_prod_stage * 16 + 0 * 16), "r"(work_full_addr + sched_prod_stage * 8)
                            : "memory");
                    }
                    sched_prod_stage += 1;
                    if (sched_prod_stage == 2) { sched_prod_stage = 0; _phase_work_empty ^= 1; }
                    mbarrier_wait(work_full_addr + (sched_cons_stage) * 8, _phase_work_full_3);
                    uint32_t clc_valid_3 = 0;
                    uint32_t _clc_x_3;
                    uint32_t clc_y_3;
                    uint32_t _clc_z_3;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%4];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %3, 1, 0, p1;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                        "}\n"
                        : "=r"(_clc_x_3), "=r"(clc_y_3), "=r"(_clc_z_3), "=r"(clc_valid_3)
                        : "r"(work_response_addr + sched_cons_stage * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (sched_cons_stage) * 8), "r"(0) : "memory");
                    sched_cons_stage += 1;
                    if (sched_cons_stage == 2) { sched_cons_stage = 0; _phase_work_full_3 ^= 1; }
                    if (clc_valid_3 == 0) {
                        break;
                    }
                }
                #pragma unroll
                for (int _tail = 0; _tail < 2; _tail++) {
                    mbarrier_wait(work_empty_addr + (sched_prod_stage) * 8, _phase_work_empty);
                    sched_prod_stage += 1;
                    if (sched_prod_stage == 2) { sched_prod_stage = 0; _phase_work_empty ^= 1; }
                }
            }
        }
    }
    // ---- Role: load_warp ----
    if (warp == 11) {
        { // load_warp_main
            unsigned int load_k_stage = 0;
            unsigned int load_v_stage = 0;
            unsigned int load_work_stage = 0;
            unsigned int load_throttle_stage = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int unit_row_3 = blockIdx.y;
            unsigned int _phase_q_empty_0 = 1;
            unsigned int _phase_k_empty = 1;
            unsigned int _phase_v_empty = 1;
            unsigned int _phase_throttle_empty = 1;
            unsigned int _phase_work_full_4 = 0;
            #pragma unroll 1
            for (int _unit_3 = 0; _unit_3 < num_queries; _unit_3++) {
                int ukeys_raw_3 = seq_lens_kv[unit_row_3 / q_len] - q_len + unit_row_3 % q_len + 1;
                int ukeys_3 = ((ukeys_raw_3 > 0) ? ukeys_raw_3 : 0);
                int unit_tiles = (ukeys_3 + 128 - 1) / 128;
                int pt_base = unit_row_3 / q_len * max_pages_per_seq;
                int q_row_global = unit_row_3 * 128 + cta_rank * 64;
                mbarrier_wait(q_empty_addr, _phase_q_empty_0);
                _phase_q_empty_0 ^= 1;
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(q_full_addr, 40960);
                    #pragma unroll
                    for (int s = 0; s < 5; s++) {
                        int q_dst = smem_q_addr + (unsigned int)(s * 8192);
                        tma_2d_gmem2smem(q_dst, (&tmap_q), s * 128, q_row_global, q_full_addr);
                    }
                }
                if (unit_tiles > 0) {
                    int pg_k0 = ((cta_rank < max_pages_per_seq) ? page_table[pt_base + cta_rank] : -1);
                    mbarrier_wait(k_empty_addr + (load_k_stage) * 8, _phase_k_empty);
                    if (cta_rank == 0) {
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((k_full_addr + (load_k_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(81920)) : "memory");
                        }
                    }
                    if (elect_sync()) {
                        int k0_dst = smem_k_addr + load_k_stage * 40960;
                        #pragma unroll
                        for (int kc = 0; kc < 5; kc++) {
                            tma_2d_gmem2smem_cta2(k0_dst + kc * 8192, (&tmap_k), kc * 128, pg_k0 * 64, ((k_full_addr + (load_k_stage) * 8) & 0xFEFFFFFF));
                        }
                    }
                    load_k_stage += 1;
                    if (load_k_stage == 2) { load_k_stage = 0; _phase_k_empty ^= 1; }
                    #pragma unroll 1
                    for (int tile_3 = 0; tile_3 < unit_tiles; tile_3++) {
                        if (unit_tiles > tile_3 + 1) {
                            int pg_k = ((2 * (tile_3 + 1) + cta_rank < max_pages_per_seq) ? page_table[pt_base + (2 * (tile_3 + 1) + cta_rank)] : -1);
                            mbarrier_wait(k_empty_addr + (load_k_stage) * 8, _phase_k_empty);
                            if (cta_rank == 0) {
                                if (elect_sync()) {
                                    asm volatile(
                                        "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                        :: "r"((k_full_addr + (load_k_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(81920)) : "memory");
                                }
                            }
                            if (elect_sync()) {
                                int dst_k = smem_k_addr + load_k_stage * 40960;
                                #pragma unroll
                                for (int kc_1 = 0; kc_1 < 5; kc_1++) {
                                    tma_2d_gmem2smem_cta2(dst_k + kc_1 * 8192, (&tmap_k), kc_1 * 128, pg_k * 64, ((k_full_addr + (load_k_stage) * 8) & 0xFEFFFFFF));
                                }
                            }
                            load_k_stage += 1;
                            if (load_k_stage == 2) { load_k_stage = 0; _phase_k_empty ^= 1; }
                        }
                        if (tile_3 > 0) {
                            int pg_v0 = ((2 * (tile_3 - 1) < max_pages_per_seq) ? page_table[pt_base + 2 * (tile_3 - 1)] : -1);
                            int pg_v1 = ((2 * (tile_3 - 1) + 1 < max_pages_per_seq) ? page_table[pt_base + (2 * (tile_3 - 1) + 1)] : -1);
                            mbarrier_wait(v_empty_addr + (load_v_stage) * 8, _phase_v_empty);
                            if (cta_rank == 0) {
                                if (elect_sync()) {
                                    asm volatile(
                                        "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                        :: "r"((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                                }
                            }
                            if (elect_sync()) {
                                int v_dst = smem_v_addr + load_v_stage * 32768;
                                tma_2d_gmem2smem_cta2(v_dst, (&tmap_v), cta_rank * 128, pg_v0 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                                tma_2d_gmem2smem_cta2(v_dst + 8192, (&tmap_v), cta_rank * 128, pg_v1 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                                tma_2d_gmem2smem_cta2(v_dst + 16384, (&tmap_v), (2 + cta_rank) * 128, pg_v0 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                                tma_2d_gmem2smem_cta2(v_dst + 24576, (&tmap_v), (2 + cta_rank) * 128, pg_v1 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                            }
                            load_v_stage += 1;
                            if (load_v_stage == 2) { load_v_stage = 0; _phase_v_empty ^= 1; }
                        }
                    }
                    if (cta_rank == 0) {
                        mbarrier_wait(throttle_empty_addr + (load_throttle_stage) * 8, _phase_throttle_empty);
                        mbarrier_arrive(throttle_full_addr + (load_throttle_stage) * 8);
                        load_throttle_stage += 1;
                        if (load_throttle_stage == 2) { load_throttle_stage = 0; _phase_throttle_empty ^= 1; }
                    }
                    int pg_vl0 = ((2 * (unit_tiles - 1) < max_pages_per_seq) ? page_table[pt_base + 2 * (unit_tiles - 1)] : -1);
                    int pg_vl1 = ((2 * (unit_tiles - 1) + 1 < max_pages_per_seq) ? page_table[pt_base + (2 * (unit_tiles - 1) + 1)] : -1);
                    mbarrier_wait(v_empty_addr + (load_v_stage) * 8, _phase_v_empty);
                    if (cta_rank == 0) {
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(65536)) : "memory");
                        }
                    }
                    if (elect_sync()) {
                        int v_dst_last = smem_v_addr + load_v_stage * 32768;
                        tma_2d_gmem2smem_cta2(v_dst_last, (&tmap_v), cta_rank * 128, pg_vl0 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                        tma_2d_gmem2smem_cta2(v_dst_last + 8192, (&tmap_v), cta_rank * 128, pg_vl1 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                        tma_2d_gmem2smem_cta2(v_dst_last + 16384, (&tmap_v), (2 + cta_rank) * 128, pg_vl0 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                        tma_2d_gmem2smem_cta2(v_dst_last + 24576, (&tmap_v), (2 + cta_rank) * 128, pg_vl1 * 64, ((v_full_addr + (load_v_stage) * 8) & 0xFEFFFFFF));
                    }
                    load_v_stage += 1;
                    if (load_v_stage == 2) { load_v_stage = 0; _phase_v_empty ^= 1; }
                } else {
                    if (cta_rank == 0) {
                        mbarrier_wait(throttle_empty_addr + (load_throttle_stage) * 8, _phase_throttle_empty);
                        mbarrier_arrive(throttle_full_addr + (load_throttle_stage) * 8);
                        load_throttle_stage += 1;
                        if (load_throttle_stage == 2) { load_throttle_stage = 0; _phase_throttle_empty ^= 1; }
                    }
                }
                mbarrier_wait(work_full_addr + (load_work_stage) * 8, _phase_work_full_4);
                uint32_t clc_valid_4 = 0;
                uint32_t _clc_x_4;
                uint32_t clc_y_4;
                uint32_t _clc_z_4;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(_clc_x_4), "=r"(clc_y_4), "=r"(_clc_z_4), "=r"(clc_valid_4)
                    : "r"(work_response_addr + load_work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (load_work_stage) * 8), "r"(0) : "memory");
                load_work_stage += 1;
                if (load_work_stage == 2) { load_work_stage = 0; _phase_work_full_4 ^= 1; }
                if (clc_valid_4 == 0) {
                    break;
                }
                unit_row_3 = (int)clc_y_4;
            }
            mbarrier_wait(q_empty_addr, _phase_q_empty_0);
            _phase_q_empty_0 ^= 1;
        }
    }

    // Cleanup
}

} // extern "C"

