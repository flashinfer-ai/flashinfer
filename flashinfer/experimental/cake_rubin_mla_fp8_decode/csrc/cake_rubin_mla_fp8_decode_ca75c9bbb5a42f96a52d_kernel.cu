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

#define TIMING 0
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




__device__ __forceinline__ void mma_ts_step(
    int taddr_out, int taddr_a, int b_lo, uint32_t b_dhi,
    uint32_t i_desc, int enable_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader, p;\n\t"
        ".reg .b32 dhi;\n\t"
        ".reg .b64 db;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "setp.ne.b32 p, %5, 0;\n\t"
        "mov.b32 dhi, %3;\n\t"
        "mov.b64 db, {%2, dhi};\n\t"
        "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], db, %4, p;\n\t"
        "}\n"
        :: "r"(taddr_out), "r"(taddr_a), "r"(b_lo), "r"(b_dhi),
           "r"(i_desc), "r"(enable_d));
}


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



__device__ __forceinline__ void elect_commit_cg1_multicast(int mbar_addr, uint16_t cta_mask) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "elect.sync _|leader, 0xFFFFFFFF;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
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


__device__ __forceinline__ void tmem_st_x4_f32(int tmem_addr, const float* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32"
        " [%0], {%1, %2, %3, %4};"
        :: "r"(tmem_addr),
           "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]));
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


__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)




__device__ __forceinline__ void tma_4d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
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





__device__ __forceinline__ void tcgen05_commit_cg1_multicast_leader(
    int mbar_addr, uint16_t cta_mask, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "setp.ne.b32 leader, %2, 0;\n\t"
        "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n\t"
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


extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_rubin_mla_fp8_decode_ca75c9bbb5a42f96a52d(const __grid_constant__ CUtensorMap tmap_q_latent, const __grid_constant__ CUtensorMap tmap_q_rope, const __grid_constant__ CUtensorMap tmap_c_latent, const __grid_constant__ CUtensorMap tmap_c_rope, int* __restrict__ page_table, int* __restrict__ cache_seqs, uint8_t* __restrict__ o_out, float* __restrict__ lse_out, float* __restrict__ part_o, float* __restrict__ part_lse, unsigned int* __restrict__ part_flag, int* __restrict__ plan_index, int* __restrict__ plan, int batch, int seq_q, int heads_log2, int page_count, float softmax_scale_log2, float skip_corr_threshold, float output_scale)
{
    // Grid-dependency payloads: written while the kernel runs, read with coherent loads only.
    asm volatile("" : "+l"(part_o));
    __builtin_assume(__isGlobal(part_o));
    asm volatile("" : "+l"(part_lse));
    __builtin_assume(__isGlobal(part_lse));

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
    #define q_done_addr (mbar_base + 0)
    #define q_tmem_full_addr (mbar_base + 8)
    #define k_full_addr (mbar_base + 16)
    #define k_empty_addr (mbar_base + 64)
    #define s_full_addr (mbar_base + 112)
    #define s_empty_addr (mbar_base + 120)
    #define p_full_addr (mbar_base + 128)
    #define pq_full_addr (mbar_base + 144)
    #define p_empty_addr (mbar_base + 160)
    #define pc_full_addr (mbar_base + 176)
    #define pc_empty_addr (mbar_base + 192)
    #define mx_full_addr (mbar_base + 208)
    #define pp_full_addr (mbar_base + 224)
    #define pr_empty_addr (mbar_base + 232)
    #define rs_full_addr (mbar_base + 240)
    #define o_full_addr (mbar_base + 248)
    #define o_empty_addr (mbar_base + 264)
    #define ring_free_addr (mbar_base + 280)
    #define merge_full_addr (mbar_base + 288)
    #define work_full_addr (mbar_base + 304)
    #define work_empty_addr (mbar_base + 320)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    uint8_t* smem_slot = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_slot_addr = smem + 1024;
    uint8_t* smem_kh = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_kh_addr = smem + 1024;
    uint8_t* smem_kh_rope = reinterpret_cast<uint8_t*>(smem_raw + 295936);
    const int smem_kh_rope_addr = smem + 295936;
    uint8_t* smem_kv = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_kv_addr = smem + 1024;
    float* smem_exchange = reinterpret_cast<float*>(smem_raw + 328704);
    const int smem_exchange_addr = smem + 328704;
    unsigned int* smem_pr = reinterpret_cast<unsigned int*>(smem_raw + 320512);
    const int smem_pr_addr = smem + 320512;
    unsigned int* cells = reinterpret_cast<unsigned int*>(smem_raw + 330240);
    const int cells_addr = smem + 330240;
    uint8_t* smem_merge = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_merge_addr = smem + 1024;
    float* smem_stage = reinterpret_cast<float*>(smem_raw + 1024);
    const int smem_stage_addr = smem + 1024;

    // Mbarrier init (42 barriers at smem_raw[0..336))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_done: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // q_tmem_full: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // --- pipeline 'k_pipe' ---
            // k_full: 6 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // k_empty: 6 barriers, init_count=2
            mbarrier_init(smem + 64, 2);
            mbarrier_init(smem + 72, 2);
            mbarrier_init(smem + 80, 2);
            mbarrier_init(smem + 88, 2);
            mbarrier_init(smem + 96, 2);
            mbarrier_init(smem + 104, 2);
            // --- pipeline 's_pipe' ---
            // s_full: 1 barriers, init_count=1
            mbarrier_init(smem + 112, 1);
            // s_empty: 1 barriers, init_count=128
            mbarrier_init(smem + 120, 128);
            // --- pipeline 'p_pipe' ---
            // p_full: 2 barriers, init_count=128
            mbarrier_init(smem + 128, 128);
            mbarrier_init(smem + 136, 128);
            // pq_full: 2 barriers, init_count=128
            mbarrier_init(smem + 144, 128);
            mbarrier_init(smem + 152, 128);
            // p_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            // --- pipeline 'pc_pipe' ---
            // pc_full: 2 barriers, init_count=128
            mbarrier_init(smem + 176, 128);
            mbarrier_init(smem + 184, 128);
            // pc_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 192, 128);
            mbarrier_init(smem + 200, 128);
            // mx_full: 2 barriers, init_count=1
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            // --- pipeline 'pr_pipe' ---
            // pp_full: 1 barriers, init_count=1
            mbarrier_init(smem + 224, 1);
            // pr_empty: 1 barriers, init_count=4
            mbarrier_init(smem + 232, 4);
            // --- pipeline 'rs_pipe' ---
            // rs_full: 1 barriers, init_count=1
            mbarrier_init(smem + 240, 1);
            // --- pipeline 'o_pipe' ---
            // o_full: 2 barriers, init_count=1
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            // o_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 264, 128);
            mbarrier_init(smem + 272, 128);
            // ring_free: 1 barriers, init_count=128
            mbarrier_init(smem + 280, 128);
            // merge_full: 2 barriers, init_count=1
            mbarrier_init(smem + 288, 1);
            mbarrier_init(smem + 296, 1);
            // --- pipeline 'work_pipe' ---
            // work_full: 2 barriers, init_count=1
            mbarrier_init(smem + 304, 1);
            mbarrier_init(smem + 312, 1);
            // work_empty: 2 barriers, init_count=960
            mbarrier_init(smem + 320, 960);
            mbarrier_init(smem + 328, 960);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (576 columns, 576 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 336);
    if (warp == 11) {
        int _tmem_hold = smem + 336;
        asm volatile("tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(576) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_tmem_scratch = taddr;
    const unsigned int tmem_q = taddr + 384;
    const unsigned int tmem_p = taddr + 64;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    }
    int seg_lo = 0;
    int seg_hi = plan_index[1] + 1;

    // ---- Role: softmax_g0 ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
        { // softmax_g0_main
            float NEG_INF = -CUDART_INF_F;
            unsigned int ps = 0;
            int peer = 1 - cta_rank;
            unsigned int pcs = 0;
            const int lane_row = warp % 4 * 32;
            int gtid = lane_row + lane;
            int st_cnt = 0;
            unsigned int wk_s = 0;
            unsigned int _phase_work_full = 0;
            unsigned int _phase_pc_empty = 1;
            unsigned int _phase_s_full = 0;
            unsigned int _phase_mx_full = 0;
            unsigned int _phase_p_empty = 1;
            unsigned int _phase_pr_empty = 1;
            unsigned int _phase_rs_full = 0;
            #pragma unroll 1
            for (int seg = seg_lo; seg < seg_hi; seg++) {
                mbarrier_wait_cluster_hint(work_full_addr + (wk_s) * 8, _phase_work_full, 10000000);
                int cnt_t = (int)cells[wk_s * 4];
                int b_t = (int)cells[wk_s * 4 + 1];
                int s_t = (int)cells[wk_s * 4 + 2];
                int n_t = (int)cells[wk_s * 4 + 3];
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wk_s) * 8), "r"(0) : "memory");
                wk_s += 1;
                if (wk_s == 2) { wk_s = 0; _phase_work_full ^= 1; }
                if (cnt_t < 0) {
                    break;
                }
                float row_max = NEG_INF;
                float row_sum = 0.0f;
                int tok_s = s_t + (gtid >> heads_log2);
                int k_bound = n_t - (seq_q - 1) + ((tok_s < seq_q) ? tok_s : seq_q - 1);
                int first_mask = (n_t - (seq_q - 1) + s_t) / 128;
                #pragma unroll 1
                for (int t = 0; t < cnt_t; t++) {
                    mbarrier_wait(pc_empty_addr + (pcs) * 8, _phase_pc_empty);
                    int gt = 0 + t;
                    int in_p2 = ((gt >= first_mask) ? 1 : 0);
                    int last_t = ((t == cnt_t - 1) ? 1 : 0);
                    int is_last = ((last_t + in_p2 > 0) ? 1 : 0);
                    mbarrier_wait(s_full_addr, _phase_s_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int s_addr = taddr + (unsigned int)(lane_row << 16);
                    alignas(8) float sv[64];
                    alignas(8) unsigned int packs[32];
                    float smax;
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                    #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                    #endif
                    asm volatile(
                        "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, [%65];"
                        : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63]), "=f"(smax)
                        : "r"(s_addr));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    float rmax = row_max;
                    if (in_p2 == 1) {
                        #pragma unroll
                        for (int c = 0; c < 64; c++) {
                            sv[c] = ((k_bound > gt * 128 + cta_rank * 64 + c) ? sv[c] : -1e+06f);
                            rmax = fmaxf(rmax, sv[c]);
                        }
                    }
                    if (in_p2 == 0) {
                        rmax = fmaxf(rmax, smax);
                    }
                    #pragma unroll
                    for (int _lp = 0; _lp < 32; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(sv[_lp*2 + 0], sv[_lp*2+1 + 0]));
                        packs[_lp] = *(uint32_t*)&_h2;
                    }
                    float rmax_new = rmax;
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(s_empty_addr);
                    int exchange_row = (int)pcs * 128 + gtid;
                    if (warp % 4 == 0) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(mx_full_addr + (pcs) * 8, 512);
                        }
                    }
                    uint32_t _cluster_mapa_0;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_0) : "r"(smem_exchange_addr + (unsigned int)(exchange_row * 4)), "r"(peer));
                    uint32_t _mbar_peer_1;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_1) : "r"(mx_full_addr + (pcs) * 8), "r"(peer));
                    asm volatile(
                        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                        :: "r"(_cluster_mapa_0), "f"(rmax_new), "r"(_mbar_peer_1) : "memory");
                    mbarrier_wait_cluster_hint(mx_full_addr + (pcs) * 8, _phase_mx_full, 10000000);
                    rmax_new = fmaxf(rmax_new, smem_exchange[exchange_row]);
                    float cf = approx_exp2((row_max - rmax_new) * softmax_scale_log2);
                    unsigned int nc = 0;
                    int meta_addr = taddr + 560 + pcs * 8 + (unsigned int)(lane_row << 16);
                    if (is_last == 0) {
                        if ((rmax_new - row_max) * softmax_scale_log2 <= skip_corr_threshold) {
                            nc = 1;
                            rmax_new = row_max;
                        }
                        alignas(8) float meta_out[4];
                        meta_out[0] = row_sum;
                        meta_out[1] = rmax_new;
                        meta_out[2] = cf;
                        meta_out[3] = reinterpret_cast<float*>(&nc)[0];
                        tmem_st_x4_f32(meta_addr, meta_out);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(pc_full_addr + (pcs) * 8);
                    }
                    alignas(8) float sc2[2];
                    sc2[0] = softmax_scale_log2;
                    sc2[1] = softmax_scale_log2;
                    alignas(8) unsigned int pb[1];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(sc2[_lp*2 + 0], sc2[_lp*2+1 + 0]));
                        pb[_lp] = *(uint32_t*)&_h2;
                    }
                    float rmax_e = ((rmax_new > -500000.0f) ? rmax_new : 0.0f);
                    alignas(8) float nm2[2];
                    nm2[0] = -rmax_e;
                    nm2[1] = -rmax_e;
                    alignas(8) unsigned int pnm[1];
                    #pragma unroll
                    for (int _lp = 0; _lp < 1; _lp++) {
                        __half2 _h2 = __float22half2_rn(make_float2(nm2[_lp*2 + 0], nm2[_lp*2+1 + 0]));
                        pnm[_lp] = *(uint32_t*)&_h2;
                    }
                    unsigned int zero_w = 0;
                    uint32_t _fma_f16x2_0;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(_fma_f16x2_0) : "r"(pnm[0]), "r"(pb[0]), "r"(zero_w));
                    alignas(8) unsigned int e4[16];
                    uint32_t fma_f16x2;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2) : "r"(packs[0]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2) : "r"(fma_f16x2));
                    uint32_t fma_f16x2_1;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1) : "r"(packs[1]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1) : "r"(fma_f16x2_1));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_2;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_2) : "r"(exp2_f16x2));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_3;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_3) : "r"(exp2_f16x2_1));
                    uint32_t pack_u16x2;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2) : "h"(_cvt_satfinite_e4m3x2_f16x2_2), "h"(_cvt_satfinite_e4m3x2_f16x2_3));
                    uint32_t f16x2_add;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add) : "r"(exp2_f16x2), "r"(exp2_f16x2_1));
                    e4[0] = pack_u16x2;
                    uint32_t fma_f16x2_0;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_0) : "r"(packs[2]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_0;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_0) : "r"(fma_f16x2_0));
                    uint32_t fma_f16x2_1_0;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_0) : "r"(packs[3]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_0;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_0) : "r"(fma_f16x2_1_0));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_4;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_4) : "r"(exp2_f16x2_0));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_5;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_5) : "r"(exp2_f16x2_1_0));
                    uint32_t pack_u16x2_0;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_0) : "h"(_cvt_satfinite_e4m3x2_f16x2_4), "h"(_cvt_satfinite_e4m3x2_f16x2_5));
                    uint32_t f16x2_add_1;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_1) : "r"(f16x2_add), "r"(exp2_f16x2_0));
                    uint32_t f16x2_add_2;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_2) : "r"(f16x2_add_1), "r"(exp2_f16x2_1_0));
                    e4[1] = pack_u16x2_0;
                    uint32_t fma_f16x2_2;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_2) : "r"(packs[4]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_2;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_2) : "r"(fma_f16x2_2));
                    uint32_t fma_f16x2_1_1;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_1) : "r"(packs[5]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_1;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_1) : "r"(fma_f16x2_1_1));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_6;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_6) : "r"(exp2_f16x2_2));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_7;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_7) : "r"(exp2_f16x2_1_1));
                    uint32_t pack_u16x2_1;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_1) : "h"(_cvt_satfinite_e4m3x2_f16x2_6), "h"(_cvt_satfinite_e4m3x2_f16x2_7));
                    uint32_t f16x2_add_3;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_3) : "r"(f16x2_add_2), "r"(exp2_f16x2_2));
                    uint32_t f16x2_add_4;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_4) : "r"(f16x2_add_3), "r"(exp2_f16x2_1_1));
                    e4[2] = pack_u16x2_1;
                    uint32_t fma_f16x2_3;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_3) : "r"(packs[6]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_3;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_3) : "r"(fma_f16x2_3));
                    uint32_t fma_f16x2_1_2;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_2) : "r"(packs[7]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_2;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_2) : "r"(fma_f16x2_1_2));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_8;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_8) : "r"(exp2_f16x2_3));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_9;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_9) : "r"(exp2_f16x2_1_2));
                    uint32_t pack_u16x2_2;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_2) : "h"(_cvt_satfinite_e4m3x2_f16x2_8), "h"(_cvt_satfinite_e4m3x2_f16x2_9));
                    uint32_t f16x2_add_5;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_5) : "r"(f16x2_add_4), "r"(exp2_f16x2_3));
                    uint32_t f16x2_add_6;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_6) : "r"(f16x2_add_5), "r"(exp2_f16x2_1_2));
                    e4[3] = pack_u16x2_2;
                    uint32_t fma_f16x2_4;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_4) : "r"(packs[8]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_4;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_4) : "r"(fma_f16x2_4));
                    uint32_t fma_f16x2_1_3;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_3) : "r"(packs[9]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_3;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_3) : "r"(fma_f16x2_1_3));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_10;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_10) : "r"(exp2_f16x2_4));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_11;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_11) : "r"(exp2_f16x2_1_3));
                    uint32_t pack_u16x2_3;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_3) : "h"(_cvt_satfinite_e4m3x2_f16x2_10), "h"(_cvt_satfinite_e4m3x2_f16x2_11));
                    uint32_t f16x2_add_7;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_7) : "r"(f16x2_add_6), "r"(exp2_f16x2_4));
                    uint32_t f16x2_add_8;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_8) : "r"(f16x2_add_7), "r"(exp2_f16x2_1_3));
                    e4[4] = pack_u16x2_3;
                    uint32_t fma_f16x2_5;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_5) : "r"(packs[10]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_5;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_5) : "r"(fma_f16x2_5));
                    uint32_t fma_f16x2_1_4;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_4) : "r"(packs[11]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_4;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_4) : "r"(fma_f16x2_1_4));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_12;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_12) : "r"(exp2_f16x2_5));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_13;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_13) : "r"(exp2_f16x2_1_4));
                    uint32_t pack_u16x2_4;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_4) : "h"(_cvt_satfinite_e4m3x2_f16x2_12), "h"(_cvt_satfinite_e4m3x2_f16x2_13));
                    uint32_t f16x2_add_9;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_9) : "r"(f16x2_add_8), "r"(exp2_f16x2_5));
                    uint32_t f16x2_add_10;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_10) : "r"(f16x2_add_9), "r"(exp2_f16x2_1_4));
                    e4[5] = pack_u16x2_4;
                    uint32_t fma_f16x2_6;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_6) : "r"(packs[12]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_6;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_6) : "r"(fma_f16x2_6));
                    uint32_t fma_f16x2_1_5;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_5) : "r"(packs[13]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_5;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_5) : "r"(fma_f16x2_1_5));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_14;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_14) : "r"(exp2_f16x2_6));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_15;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_15) : "r"(exp2_f16x2_1_5));
                    uint32_t pack_u16x2_5;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_5) : "h"(_cvt_satfinite_e4m3x2_f16x2_14), "h"(_cvt_satfinite_e4m3x2_f16x2_15));
                    uint32_t f16x2_add_11;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_11) : "r"(f16x2_add_10), "r"(exp2_f16x2_6));
                    uint32_t f16x2_add_12;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_12) : "r"(f16x2_add_11), "r"(exp2_f16x2_1_5));
                    e4[6] = pack_u16x2_5;
                    uint32_t fma_f16x2_7;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_7) : "r"(packs[14]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_7;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_7) : "r"(fma_f16x2_7));
                    uint32_t fma_f16x2_1_6;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_6) : "r"(packs[15]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_6;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_6) : "r"(fma_f16x2_1_6));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_16;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_16) : "r"(exp2_f16x2_7));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_17;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_17) : "r"(exp2_f16x2_1_6));
                    uint32_t pack_u16x2_6;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_6) : "h"(_cvt_satfinite_e4m3x2_f16x2_16), "h"(_cvt_satfinite_e4m3x2_f16x2_17));
                    uint32_t f16x2_add_13;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_13) : "r"(f16x2_add_12), "r"(exp2_f16x2_7));
                    uint32_t f16x2_add_14;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_14) : "r"(f16x2_add_13), "r"(exp2_f16x2_1_6));
                    e4[7] = pack_u16x2_6;
                    uint32_t fma_f16x2_8;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_8) : "r"(packs[16]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_8;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_8) : "r"(fma_f16x2_8));
                    uint32_t fma_f16x2_1_7;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_7) : "r"(packs[17]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_7;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_7) : "r"(fma_f16x2_1_7));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_18;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_18) : "r"(exp2_f16x2_8));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_19;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_19) : "r"(exp2_f16x2_1_7));
                    uint32_t pack_u16x2_7;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_7) : "h"(_cvt_satfinite_e4m3x2_f16x2_18), "h"(_cvt_satfinite_e4m3x2_f16x2_19));
                    uint32_t f16x2_add_15;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_15) : "r"(f16x2_add_14), "r"(exp2_f16x2_8));
                    uint32_t f16x2_add_16;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_16) : "r"(f16x2_add_15), "r"(exp2_f16x2_1_7));
                    e4[8] = pack_u16x2_7;
                    uint32_t fma_f16x2_9;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_9) : "r"(packs[18]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_9;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_9) : "r"(fma_f16x2_9));
                    uint32_t fma_f16x2_1_8;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_8) : "r"(packs[19]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_8;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_8) : "r"(fma_f16x2_1_8));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_20;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_20) : "r"(exp2_f16x2_9));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_21;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_21) : "r"(exp2_f16x2_1_8));
                    uint32_t pack_u16x2_8;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_8) : "h"(_cvt_satfinite_e4m3x2_f16x2_20), "h"(_cvt_satfinite_e4m3x2_f16x2_21));
                    uint32_t f16x2_add_17;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_17) : "r"(f16x2_add_16), "r"(exp2_f16x2_9));
                    uint32_t f16x2_add_18;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_18) : "r"(f16x2_add_17), "r"(exp2_f16x2_1_8));
                    e4[9] = pack_u16x2_8;
                    uint32_t fma_f16x2_10;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_10) : "r"(packs[20]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_10;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_10) : "r"(fma_f16x2_10));
                    uint32_t fma_f16x2_1_9;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_9) : "r"(packs[21]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_9;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_9) : "r"(fma_f16x2_1_9));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(exp2_f16x2_10));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(exp2_f16x2_1_9));
                    uint32_t pack_u16x2_9;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_9) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
                    uint32_t f16x2_add_19;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_19) : "r"(f16x2_add_18), "r"(exp2_f16x2_10));
                    uint32_t f16x2_add_20;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_20) : "r"(f16x2_add_19), "r"(exp2_f16x2_1_9));
                    e4[10] = pack_u16x2_9;
                    uint32_t fma_f16x2_11;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_11) : "r"(packs[22]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_11;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_11) : "r"(fma_f16x2_11));
                    uint32_t fma_f16x2_1_10;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_10) : "r"(packs[23]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_10;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_10) : "r"(fma_f16x2_1_10));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_24;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_24) : "r"(exp2_f16x2_11));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_25;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_25) : "r"(exp2_f16x2_1_10));
                    uint32_t pack_u16x2_10;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_10) : "h"(_cvt_satfinite_e4m3x2_f16x2_24), "h"(_cvt_satfinite_e4m3x2_f16x2_25));
                    uint32_t f16x2_add_21;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_21) : "r"(f16x2_add_20), "r"(exp2_f16x2_11));
                    uint32_t f16x2_add_22;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_22) : "r"(f16x2_add_21), "r"(exp2_f16x2_1_10));
                    e4[11] = pack_u16x2_10;
                    uint32_t fma_f16x2_12;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_12) : "r"(packs[24]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_12;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_12) : "r"(fma_f16x2_12));
                    uint32_t fma_f16x2_1_11;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_11) : "r"(packs[25]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_11;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_11) : "r"(fma_f16x2_1_11));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_26;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_26) : "r"(exp2_f16x2_12));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_27;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_27) : "r"(exp2_f16x2_1_11));
                    uint32_t pack_u16x2_11;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_11) : "h"(_cvt_satfinite_e4m3x2_f16x2_26), "h"(_cvt_satfinite_e4m3x2_f16x2_27));
                    uint32_t f16x2_add_23;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_23) : "r"(f16x2_add_22), "r"(exp2_f16x2_12));
                    uint32_t f16x2_add_24;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_24) : "r"(f16x2_add_23), "r"(exp2_f16x2_1_11));
                    e4[12] = pack_u16x2_11;
                    uint32_t fma_f16x2_13;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_13) : "r"(packs[26]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_13;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_13) : "r"(fma_f16x2_13));
                    uint32_t fma_f16x2_1_12;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_12) : "r"(packs[27]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_12;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_12) : "r"(fma_f16x2_1_12));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_28;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_28) : "r"(exp2_f16x2_13));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_29;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_29) : "r"(exp2_f16x2_1_12));
                    uint32_t pack_u16x2_12;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_12) : "h"(_cvt_satfinite_e4m3x2_f16x2_28), "h"(_cvt_satfinite_e4m3x2_f16x2_29));
                    uint32_t f16x2_add_25;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_25) : "r"(f16x2_add_24), "r"(exp2_f16x2_13));
                    uint32_t f16x2_add_26;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_26) : "r"(f16x2_add_25), "r"(exp2_f16x2_1_12));
                    e4[13] = pack_u16x2_12;
                    uint32_t fma_f16x2_14;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_14) : "r"(packs[28]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_14;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_14) : "r"(fma_f16x2_14));
                    uint32_t fma_f16x2_1_13;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_13) : "r"(packs[29]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_13;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_13) : "r"(fma_f16x2_1_13));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_30;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_30) : "r"(exp2_f16x2_14));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_31;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_31) : "r"(exp2_f16x2_1_13));
                    uint32_t pack_u16x2_13;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_13) : "h"(_cvt_satfinite_e4m3x2_f16x2_30), "h"(_cvt_satfinite_e4m3x2_f16x2_31));
                    uint32_t f16x2_add_27;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_27) : "r"(f16x2_add_26), "r"(exp2_f16x2_14));
                    uint32_t f16x2_add_28;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_28) : "r"(f16x2_add_27), "r"(exp2_f16x2_1_13));
                    e4[14] = pack_u16x2_13;
                    uint32_t fma_f16x2_15;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_15) : "r"(packs[30]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_15;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_15) : "r"(fma_f16x2_15));
                    uint32_t fma_f16x2_1_14;
                    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(fma_f16x2_1_14) : "r"(packs[31]), "r"(pb[0]), "r"(_fma_f16x2_0));
                    uint32_t exp2_f16x2_1_14;
                    asm("ex2.approx.f16x2 %0, %1;" : "=r"(exp2_f16x2_1_14) : "r"(fma_f16x2_1_14));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_32;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_32) : "r"(exp2_f16x2_15));
                    uint16_t _cvt_satfinite_e4m3x2_f16x2_33;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_33) : "r"(exp2_f16x2_1_14));
                    uint32_t pack_u16x2_14;
                    asm("mov.b32 %0, {%1, %2};" : "=r"(pack_u16x2_14) : "h"(_cvt_satfinite_e4m3x2_f16x2_32), "h"(_cvt_satfinite_e4m3x2_f16x2_33));
                    uint32_t f16x2_add_29;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_29) : "r"(f16x2_add_28), "r"(exp2_f16x2_15));
                    uint32_t f16x2_add_30;
                    asm("add.f16x2 %0, %1, %2;" : "=r"(f16x2_add_30) : "r"(f16x2_add_29), "r"(exp2_f16x2_1_14));
                    e4[15] = pack_u16x2_14;
                    mbarrier_wait(p_empty_addr + (ps) * 8, _phase_p_empty);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int p_addr = taddr + 64 + ps * 32 + (unsigned int)(cta_rank * 16) + (unsigned int)(lane_row << 16);
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(p_addr), "r"(*reinterpret_cast<const uint32_t*>(&e4[0])), "r"(*reinterpret_cast<const uint32_t*>(&e4[1])), "r"(*reinterpret_cast<const uint32_t*>(&e4[2])), "r"(*reinterpret_cast<const uint32_t*>(&e4[3])), "r"(*reinterpret_cast<const uint32_t*>(&e4[4])), "r"(*reinterpret_cast<const uint32_t*>(&e4[5])), "r"(*reinterpret_cast<const uint32_t*>(&e4[6])), "r"(*reinterpret_cast<const uint32_t*>(&e4[7])), "r"(*reinterpret_cast<const uint32_t*>(&e4[8])), "r"(*reinterpret_cast<const uint32_t*>(&e4[9])), "r"(*reinterpret_cast<const uint32_t*>(&e4[10])), "r"(*reinterpret_cast<const uint32_t*>(&e4[11])), "r"(*reinterpret_cast<const uint32_t*>(&e4[12])), "r"(*reinterpret_cast<const uint32_t*>(&e4[13])), "r"(*reinterpret_cast<const uint32_t*>(&e4[14])), "r"(*reinterpret_cast<const uint32_t*>(&e4[15])));
                    mbarrier_wait(pr_empty_addr, _phase_pr_empty);
                    uint32_t _cluster_mapa_34;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_34) : "r"(smem_pr_addr + (unsigned int)(gtid * 16)), "r"(peer));
                    uint32_t _mbar_peer_35;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_35) : "r"(pp_full_addr), "r"(peer));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_cluster_mapa_34), "r"(e4[0]), "r"(e4[1]), "r"(e4[2]), "r"(e4[3]), "r"(_mbar_peer_35) : "memory");
                    uint32_t _cluster_mapa_36;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_36) : "r"(smem_pr_addr + (unsigned int)(2048 + gtid * 16)), "r"(peer));
                    uint32_t _mbar_peer_37;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_37) : "r"(pp_full_addr), "r"(peer));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_cluster_mapa_36), "r"(e4[4]), "r"(e4[5]), "r"(e4[6]), "r"(e4[7]), "r"(_mbar_peer_37) : "memory");
                    uint32_t _cluster_mapa_38;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_38) : "r"(smem_pr_addr + (unsigned int)(4096 + gtid * 16)), "r"(peer));
                    uint32_t _mbar_peer_39;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_39) : "r"(pp_full_addr), "r"(peer));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_cluster_mapa_38), "r"(e4[8]), "r"(e4[9]), "r"(e4[10]), "r"(e4[11]), "r"(_mbar_peer_39) : "memory");
                    uint32_t _cluster_mapa_40;
                    asm volatile(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_cluster_mapa_40) : "r"(smem_pr_addr + (unsigned int)(6144 + gtid * 16)), "r"(peer));
                    uint32_t _mbar_peer_41;
                    asm(
                        "mapa.shared::cluster.u32 %0, %1, %2;"
                        : "=r"(_mbar_peer_41) : "r"(pp_full_addr), "r"(peer));
                    asm volatile(
                        "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                        :: "r"(_cluster_mapa_40), "r"(e4[12]), "r"(e4[13]), "r"(e4[14]), "r"(e4[15]), "r"(_mbar_peer_41) : "memory");
                    _phase_pr_empty ^= 1;
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(p_full_addr + (ps) * 8);
                    st_cnt = st_cnt + 1;
                    row_sum = row_sum * cf;
                    float _cvt_f32_f16_42;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_42) : "h"((uint16_t)(f16x2_add_30 & 65535)));
                    float _cvt_f32_f16_43;
                    asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_43) : "h"((uint16_t)(f16x2_add_30 >> 16)));
                    float _f16x2_sum = _cvt_f32_f16_42 + _cvt_f32_f16_43;
                    row_sum = row_sum + _f16x2_sum;
                    if (is_last == 1) {
                        nc = 0;
                        if ((rmax_new - row_max) * softmax_scale_log2 <= skip_corr_threshold) {
                            nc = 1;
                            rmax_new = row_max;
                        }
                        alignas(8) float meta_last[4];
                        meta_last[0] = row_sum;
                        meta_last[1] = rmax_new;
                        meta_last[2] = cf;
                        meta_last[3] = reinterpret_cast<float*>(&nc)[0];
                        tmem_st_x4_f32(meta_addr, meta_last);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        if (warp % 4 == 0) {
                            if (elect_sync()) {
                                mbarrier_arrive_expect_tx(rs_full_addr, 512);
                            }
                        }
                        uint32_t _cluster_mapa_44;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_cluster_mapa_44) : "r"(smem_exchange_addr + (unsigned int)((256 + gtid) * 4)), "r"(peer));
                        uint32_t _mbar_peer_45;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_45) : "r"(rs_full_addr), "r"(peer));
                        asm volatile(
                            "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                            :: "r"(_cluster_mapa_44), "f"(row_sum), "r"(_mbar_peer_45) : "memory");
                        mbarrier_wait_cluster_hint(rs_full_addr, _phase_rs_full, 10000000);
                        _phase_rs_full ^= 1;
                        alignas(8) float meta_peer[1];
                        meta_peer[0] = smem_exchange[256 + gtid];
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x1.b32"
                            " [%0], {%1};"
                            :: "r"(meta_addr + 4), "f"(meta_peer[0]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(pc_full_addr + (pcs) * 8);
                    }
                    row_max = rmax_new;
                    _phase_s_full ^= 1;
                    ps += 1;
                    if (ps == 2) { ps = 0; _phase_p_empty ^= 1; }
                    pcs += 1;
                    if (pcs == 2) { pcs = 0; _phase_pc_empty ^= 1; _phase_mx_full ^= 1; }
                }
            }
            #pragma unroll
            for (int _tail = 0; _tail < 2; _tail++) {
                mbarrier_wait(p_empty_addr + (ps) * 8, _phase_p_empty);
                ps += 1;
                if (ps == 2) { ps = 0; _phase_p_empty ^= 1; }
            }
        }
    }
    // ---- Role: correction ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
        { // correction_main
            unsigned int cc_stage = 0;
            unsigned int co_stage = 0;
            const int lane_row_c = warp % 4 * 32;
            int gtid_c = lane_row_c + lane;
            int head_c = gtid_c;
            unsigned int tc_prev = 0;
            unsigned int tc_pcfull = 0;
            unsigned int tc_meta = 0;
            unsigned int tc_ofull = 0;
            unsigned int tc_rescale = 0;
            unsigned int tc_epi = 0;
            unsigned int tc_cnt = 0;
            unsigned int tc_rs_ld = 0;
            unsigned int tc_rs_mul = 0;
            unsigned int tc_rs_st = 0;
            unsigned int tc_rs_n = 0;
            unsigned int tc_r0 = 0;
            unsigned int tc_r1 = 0;
            unsigned int tc_start = 0;
            unsigned int tc_drain = 0;
            unsigned int tc_pcfull_first = 0;
            unsigned int tc_pcfull_wi0 = 0;
            unsigned int wk_c = 0;
            unsigned int _phase_work_full_1 = 0;
            unsigned int _phase_pc_full = 0;
            unsigned int _phase_o_full = 0;
            #pragma unroll 1
            for (int seg_1 = seg_lo; seg_1 < seg_hi; seg_1++) {
                mbarrier_wait_cluster_hint(work_full_addr + (wk_c) * 8, _phase_work_full_1, 10000000);
                int cnt_t_1 = (int)cells[wk_c * 4];
                int b_t_1 = (int)cells[wk_c * 4 + 1];
                int s_t_1 = (int)cells[wk_c * 4 + 2];
                int n_t_1 = (int)cells[wk_c * 4 + 3];
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wk_c) * 8), "r"(0) : "memory");
                wk_c += 1;
                if (wk_c == 2) { wk_c = 0; _phase_work_full_1 ^= 1; }
                if (cnt_t_1 < 0) {
                    break;
                }
                int row0 = b_t_1 * seq_q + s_t_1 << heads_log2;
                int toks = seq_q - s_t_1;
                int live = ((toks < 128 >> heads_log2) ? toks : 128 >> heads_log2) << heads_log2;
                #pragma unroll 1
                for (int t_1 = 0; t_1 < cnt_t_1; t_1++) {
                    mbarrier_wait(pc_full_addr + (cc_stage) * 8, _phase_pc_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) float _tmem_load_2[8];
                    tmem_ld_x8(&_tmem_load_2[0], taddr + 560 + cc_stage * 8 + (unsigned int)(lane_row_c << 16));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(pc_empty_addr + (cc_stage) * 8);
                    cc_stage += 1;
                    if (cc_stage == 2) { cc_stage = 0; _phase_pc_full ^= 1; }
                    float row_sum_c = _tmem_load_2[0] + _tmem_load_2[4];
                    float row_max_c = _tmem_load_2[1];
                    float cf_c = _tmem_load_2[2];
                    unsigned int nc_c = 0;
                    float _bit_cast_src_0 = _tmem_load_2[3];
                    nc_c = reinterpret_cast<unsigned int*>(&_bit_cast_src_0)[0];
                    if (t_1 > 0) {
                        int _vote_0 = __all_sync(0xFFFFFFFF, nc_c == 1);
                        #pragma unroll
                        for (int a = 0; a < 2; a++) {
                            mbarrier_wait(o_full_addr + (co_stage) * 8, _phase_o_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            if (_vote_0 == 0) {
                                int o_col0 = taddr + 128 + (unsigned int)(a * 128) + (unsigned int)(lane_row_c << 16);
                                alignas(8) float _tmem_load_3[32];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                    : "=f"(_tmem_load_3[0]), "=f"(_tmem_load_3[1]), "=f"(_tmem_load_3[2]), "=f"(_tmem_load_3[3]), "=f"(_tmem_load_3[4]), "=f"(_tmem_load_3[5]), "=f"(_tmem_load_3[6]), "=f"(_tmem_load_3[7]), "=f"(_tmem_load_3[8]), "=f"(_tmem_load_3[9]), "=f"(_tmem_load_3[10]), "=f"(_tmem_load_3[11]), "=f"(_tmem_load_3[12]), "=f"(_tmem_load_3[13]), "=f"(_tmem_load_3[14]), "=f"(_tmem_load_3[15]), "=f"(_tmem_load_3[16]), "=f"(_tmem_load_3[17]), "=f"(_tmem_load_3[18]), "=f"(_tmem_load_3[19]), "=f"(_tmem_load_3[20]), "=f"(_tmem_load_3[21]), "=f"(_tmem_load_3[22]), "=f"(_tmem_load_3[23]), "=f"(_tmem_load_3[24]), "=f"(_tmem_load_3[25]), "=f"(_tmem_load_3[26]), "=f"(_tmem_load_3[27]), "=f"(_tmem_load_3[28]), "=f"(_tmem_load_3[29]), "=f"(_tmem_load_3[30]), "=f"(_tmem_load_3[31])
                                    : "r"(o_col0));
                                alignas(8) float _tmem_load_4[32];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                    : "=f"(_tmem_load_4[0]), "=f"(_tmem_load_4[1]), "=f"(_tmem_load_4[2]), "=f"(_tmem_load_4[3]), "=f"(_tmem_load_4[4]), "=f"(_tmem_load_4[5]), "=f"(_tmem_load_4[6]), "=f"(_tmem_load_4[7]), "=f"(_tmem_load_4[8]), "=f"(_tmem_load_4[9]), "=f"(_tmem_load_4[10]), "=f"(_tmem_load_4[11]), "=f"(_tmem_load_4[12]), "=f"(_tmem_load_4[13]), "=f"(_tmem_load_4[14]), "=f"(_tmem_load_4[15]), "=f"(_tmem_load_4[16]), "=f"(_tmem_load_4[17]), "=f"(_tmem_load_4[18]), "=f"(_tmem_load_4[19]), "=f"(_tmem_load_4[20]), "=f"(_tmem_load_4[21]), "=f"(_tmem_load_4[22]), "=f"(_tmem_load_4[23]), "=f"(_tmem_load_4[24]), "=f"(_tmem_load_4[25]), "=f"(_tmem_load_4[26]), "=f"(_tmem_load_4[27]), "=f"(_tmem_load_4[28]), "=f"(_tmem_load_4[29]), "=f"(_tmem_load_4[30]), "=f"(_tmem_load_4[31])
                                    : "r"(o_col0 + 32));
                                alignas(8) float _tmem_load_5[32];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                    : "=f"(_tmem_load_5[0]), "=f"(_tmem_load_5[1]), "=f"(_tmem_load_5[2]), "=f"(_tmem_load_5[3]), "=f"(_tmem_load_5[4]), "=f"(_tmem_load_5[5]), "=f"(_tmem_load_5[6]), "=f"(_tmem_load_5[7]), "=f"(_tmem_load_5[8]), "=f"(_tmem_load_5[9]), "=f"(_tmem_load_5[10]), "=f"(_tmem_load_5[11]), "=f"(_tmem_load_5[12]), "=f"(_tmem_load_5[13]), "=f"(_tmem_load_5[14]), "=f"(_tmem_load_5[15]), "=f"(_tmem_load_5[16]), "=f"(_tmem_load_5[17]), "=f"(_tmem_load_5[18]), "=f"(_tmem_load_5[19]), "=f"(_tmem_load_5[20]), "=f"(_tmem_load_5[21]), "=f"(_tmem_load_5[22]), "=f"(_tmem_load_5[23]), "=f"(_tmem_load_5[24]), "=f"(_tmem_load_5[25]), "=f"(_tmem_load_5[26]), "=f"(_tmem_load_5[27]), "=f"(_tmem_load_5[28]), "=f"(_tmem_load_5[29]), "=f"(_tmem_load_5[30]), "=f"(_tmem_load_5[31])
                                    : "r"(o_col0 + 64));
                                alignas(8) float _tmem_load_6[32];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                    : "=f"(_tmem_load_6[0]), "=f"(_tmem_load_6[1]), "=f"(_tmem_load_6[2]), "=f"(_tmem_load_6[3]), "=f"(_tmem_load_6[4]), "=f"(_tmem_load_6[5]), "=f"(_tmem_load_6[6]), "=f"(_tmem_load_6[7]), "=f"(_tmem_load_6[8]), "=f"(_tmem_load_6[9]), "=f"(_tmem_load_6[10]), "=f"(_tmem_load_6[11]), "=f"(_tmem_load_6[12]), "=f"(_tmem_load_6[13]), "=f"(_tmem_load_6[14]), "=f"(_tmem_load_6[15]), "=f"(_tmem_load_6[16]), "=f"(_tmem_load_6[17]), "=f"(_tmem_load_6[18]), "=f"(_tmem_load_6[19]), "=f"(_tmem_load_6[20]), "=f"(_tmem_load_6[21]), "=f"(_tmem_load_6[22]), "=f"(_tmem_load_6[23]), "=f"(_tmem_load_6[24]), "=f"(_tmem_load_6[25]), "=f"(_tmem_load_6[26]), "=f"(_tmem_load_6[27]), "=f"(_tmem_load_6[28]), "=f"(_tmem_load_6[29]), "=f"(_tmem_load_6[30]), "=f"(_tmem_load_6[31])
                                    : "r"(o_col0 + 96));
                                asm volatile("tcgen05.wait::ld.sync.aligned;");
                                const float2 _scale2_1 = {cf_c, cf_c};
                                #pragma unroll
                                for (int _ls = 0; _ls < 16; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_3)[_ls], _scale2_1);
                                const float2 _scale2_2 = {cf_c, cf_c};
                                #pragma unroll
                                for (int _ls = 0; _ls < 16; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_4)[_ls], _scale2_2);
                                const float2 _scale2_3 = {cf_c, cf_c};
                                #pragma unroll
                                for (int _ls = 0; _ls < 16; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_5)[_ls], _scale2_3);
                                const float2 _scale2_4 = {cf_c, cf_c};
                                #pragma unroll
                                for (int _ls = 0; _ls < 16; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_6)[_ls], _scale2_4);
                                tmem_st_x32_f32(o_col0, _tmem_load_3);
                                tmem_st_x32_f32(o_col0 + 32, _tmem_load_4);
                                tmem_st_x32_f32(o_col0 + 64, _tmem_load_5);
                                tmem_st_x32_f32(o_col0 + 96, _tmem_load_6);
                            }
                            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(o_empty_addr + (co_stage) * 8);
                            co_stage += 1;
                            if (co_stage == 2) { co_stage = 0; _phase_o_full ^= 1; }
                        }
                    }
                    if (t_1 == cnt_t_1 - 1) {
                        float _rcp_5 = approx_rcp(row_sum_c);
                        float rcp_c = ((row_sum_c > 0.0f) ? _rcp_5 : 0.0f);
                        float _log2_6;
                        asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_6) : "f"(row_sum_c));
                        float lse_c = __fmaf_rn(softmax_scale_log2, row_max_c, _log2_6);
                        int part_base_c = (0 * 2 + cta_rank) * 16384 + warp % 4 * 256 + lane * 8;
                        if (cta_rank == 0) {
                            if (head_c < live) {
                                *(reinterpret_cast<float*>(lse_out + (row0 + head_c)) + (0)) = lse_c;
                            }
                        }
                        #pragma unroll
                        for (int a_1 = 0; a_1 < 2; a_1++) {
                            mbarrier_wait(o_full_addr + (co_stage) * 8, _phase_o_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int o_col0d = taddr + 128 + (unsigned int)(a_1 * 128) + (unsigned int)(lane_row_c << 16);
                            alignas(8) float o_d[128];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(o_d[0]), "=f"(o_d[1]), "=f"(o_d[2]), "=f"(o_d[3]), "=f"(o_d[4]), "=f"(o_d[5]), "=f"(o_d[6]), "=f"(o_d[7]), "=f"(o_d[8]), "=f"(o_d[9]), "=f"(o_d[10]), "=f"(o_d[11]), "=f"(o_d[12]), "=f"(o_d[13]), "=f"(o_d[14]), "=f"(o_d[15]), "=f"(o_d[16]), "=f"(o_d[17]), "=f"(o_d[18]), "=f"(o_d[19]), "=f"(o_d[20]), "=f"(o_d[21]), "=f"(o_d[22]), "=f"(o_d[23]), "=f"(o_d[24]), "=f"(o_d[25]), "=f"(o_d[26]), "=f"(o_d[27]), "=f"(o_d[28]), "=f"(o_d[29]), "=f"(o_d[30]), "=f"(o_d[31])
                                : "r"(o_col0d));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(o_d[32]), "=f"(o_d[33]), "=f"(o_d[34]), "=f"(o_d[35]), "=f"(o_d[36]), "=f"(o_d[37]), "=f"(o_d[38]), "=f"(o_d[39]), "=f"(o_d[40]), "=f"(o_d[41]), "=f"(o_d[42]), "=f"(o_d[43]), "=f"(o_d[44]), "=f"(o_d[45]), "=f"(o_d[46]), "=f"(o_d[47]), "=f"(o_d[48]), "=f"(o_d[49]), "=f"(o_d[50]), "=f"(o_d[51]), "=f"(o_d[52]), "=f"(o_d[53]), "=f"(o_d[54]), "=f"(o_d[55]), "=f"(o_d[56]), "=f"(o_d[57]), "=f"(o_d[58]), "=f"(o_d[59]), "=f"(o_d[60]), "=f"(o_d[61]), "=f"(o_d[62]), "=f"(o_d[63])
                                : "r"(o_col0d + 32));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(o_d[64]), "=f"(o_d[65]), "=f"(o_d[66]), "=f"(o_d[67]), "=f"(o_d[68]), "=f"(o_d[69]), "=f"(o_d[70]), "=f"(o_d[71]), "=f"(o_d[72]), "=f"(o_d[73]), "=f"(o_d[74]), "=f"(o_d[75]), "=f"(o_d[76]), "=f"(o_d[77]), "=f"(o_d[78]), "=f"(o_d[79]), "=f"(o_d[80]), "=f"(o_d[81]), "=f"(o_d[82]), "=f"(o_d[83]), "=f"(o_d[84]), "=f"(o_d[85]), "=f"(o_d[86]), "=f"(o_d[87]), "=f"(o_d[88]), "=f"(o_d[89]), "=f"(o_d[90]), "=f"(o_d[91]), "=f"(o_d[92]), "=f"(o_d[93]), "=f"(o_d[94]), "=f"(o_d[95])
                                : "r"(o_col0d + 64));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(o_d[96]), "=f"(o_d[97]), "=f"(o_d[98]), "=f"(o_d[99]), "=f"(o_d[100]), "=f"(o_d[101]), "=f"(o_d[102]), "=f"(o_d[103]), "=f"(o_d[104]), "=f"(o_d[105]), "=f"(o_d[106]), "=f"(o_d[107]), "=f"(o_d[108]), "=f"(o_d[109]), "=f"(o_d[110]), "=f"(o_d[111]), "=f"(o_d[112]), "=f"(o_d[113]), "=f"(o_d[114]), "=f"(o_d[115]), "=f"(o_d[116]), "=f"(o_d[117]), "=f"(o_d[118]), "=f"(o_d[119]), "=f"(o_d[120]), "=f"(o_d[121]), "=f"(o_d[122]), "=f"(o_d[123]), "=f"(o_d[124]), "=f"(o_d[125]), "=f"(o_d[126]), "=f"(o_d[127])
                                : "r"(o_col0d + 96));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            mbarrier_arrive(o_empty_addr + (co_stage) * 8);
                            co_stage += 1;
                            if (co_stage == 2) { co_stage = 0; _phase_o_full ^= 1; }
                            const float2 _scale2_7 = {output_scale, output_scale};
                            #pragma unroll
                            for (int _ls = 0; _ls < 64; _ls++)
                                mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_d)[_ls], _scale2_7);
                            const float2 _scale2_8 = {rcp_c, rcp_c};
                            #pragma unroll
                            for (int _ls = 0; _ls < 64; _ls++)
                                mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_d)[_ls], _scale2_8);
                            if (head_c < live) {
                                int o_base_d = ((row0 + head_c) * 512 + a_1 * 256 + cta_rank * 128) * 2;
                                alignas(8) unsigned int o_pkd[64];
                                #pragma unroll
                                for (int _lp = 0; _lp < 64; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_d[_lp*2 + 0], o_d[_lp*2+1 + 0]));
                                    o_pkd[_lp] = *(uint32_t*)&_bf2;
                                }
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + o_base_d), "r"(o_pkd[(0) + 0]), "r"(o_pkd[(0) + 1]), "r"(o_pkd[(0) + 2]), "r"(o_pkd[(0) + 3]), "r"(o_pkd[(0) + 4]), "r"(o_pkd[(0) + 5]), "r"(o_pkd[(0) + 6]), "r"(o_pkd[(0) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 32)), "r"(o_pkd[(8) + 0]), "r"(o_pkd[(8) + 1]), "r"(o_pkd[(8) + 2]), "r"(o_pkd[(8) + 3]), "r"(o_pkd[(8) + 4]), "r"(o_pkd[(8) + 5]), "r"(o_pkd[(8) + 6]), "r"(o_pkd[(8) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 64)), "r"(o_pkd[(16) + 0]), "r"(o_pkd[(16) + 1]), "r"(o_pkd[(16) + 2]), "r"(o_pkd[(16) + 3]), "r"(o_pkd[(16) + 4]), "r"(o_pkd[(16) + 5]), "r"(o_pkd[(16) + 6]), "r"(o_pkd[(16) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 96)), "r"(o_pkd[(24) + 0]), "r"(o_pkd[(24) + 1]), "r"(o_pkd[(24) + 2]), "r"(o_pkd[(24) + 3]), "r"(o_pkd[(24) + 4]), "r"(o_pkd[(24) + 5]), "r"(o_pkd[(24) + 6]), "r"(o_pkd[(24) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 128)), "r"(o_pkd[(32) + 0]), "r"(o_pkd[(32) + 1]), "r"(o_pkd[(32) + 2]), "r"(o_pkd[(32) + 3]), "r"(o_pkd[(32) + 4]), "r"(o_pkd[(32) + 5]), "r"(o_pkd[(32) + 6]), "r"(o_pkd[(32) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 160)), "r"(o_pkd[(40) + 0]), "r"(o_pkd[(40) + 1]), "r"(o_pkd[(40) + 2]), "r"(o_pkd[(40) + 3]), "r"(o_pkd[(40) + 4]), "r"(o_pkd[(40) + 5]), "r"(o_pkd[(40) + 6]), "r"(o_pkd[(40) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 192)), "r"(o_pkd[(48) + 0]), "r"(o_pkd[(48) + 1]), "r"(o_pkd[(48) + 2]), "r"(o_pkd[(48) + 3]), "r"(o_pkd[(48) + 4]), "r"(o_pkd[(48) + 5]), "r"(o_pkd[(48) + 6]), "r"(o_pkd[(48) + 7]) : "memory");
                                asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" :: "l"(o_out + (o_base_d + 224)), "r"(o_pkd[(56) + 0]), "r"(o_pkd[(56) + 1]), "r"(o_pkd[(56) + 2]), "r"(o_pkd[(56) + 3]), "r"(o_pkd[(56) + 4]), "r"(o_pkd[(56) + 5]), "r"(o_pkd[(56) + 6]), "r"(o_pkd[(56) + 7]) : "memory");
                            }
                        }
                    }
                }
                if (cnt_t_1 == 0) {
                }
                tc_cnt = tc_cnt + 1;
            }
        }
    }
    // ---- Role: mma_qk_warp ----
    if (warp == 8) {
        { // mma_qk_warp_main
            unsigned int tm_start = 0;
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_q_latent))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_q_rope))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_c_latent))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_c_rope))) : "memory");
            unsigned int mk_stage = 0;
            unsigned int tm_prev = 0;
            unsigned int tm_sempty = 0;
            unsigned int tm_kfull = 0;
            unsigned int tm_issue = 0;
            unsigned int tm_cnt = 0;
            unsigned int tm_qfull = 0;
            unsigned int wk_m = 0;
            unsigned int _phase_work_full_2 = 0;
            unsigned int _phase_q_done_0 = 1;
            unsigned int _phase_k_full = 0;
            unsigned int _phase_q_tmem_full_0 = 0;
            unsigned int _phase_s_empty = 1;
            #pragma unroll 1
            for (int seg_2 = seg_lo; seg_2 < seg_hi; seg_2++) {
                mbarrier_wait_cluster_hint(work_full_addr + (wk_m) * 8, _phase_work_full_2, 10000000);
                int cnt_t_2 = (int)cells[wk_m * 4];
                int b_t_2 = (int)cells[wk_m * 4 + 1];
                int s_t_2 = (int)cells[wk_m * 4 + 2];
                int n_t_2 = (int)cells[wk_m * 4 + 3];
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wk_m) * 8), "r"(0) : "memory");
                wk_m += 1;
                if (wk_m == 2) { wk_m = 0; _phase_work_full_2 ^= 1; }
                if (cnt_t_2 < 0) {
                    break;
                }
                int has_work_m = ((cnt_t_2 > 0) ? 1 : 0);
                #pragma unroll 1
                for (int _g = 0; _g < has_work_m; _g++) {
                    mbarrier_wait(q_done_addr, _phase_q_done_0);
                    mbarrier_wait(k_full_addr + (mk_stage) * 8, _phase_k_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    uint32_t _elected_0 = elect_sync();
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_1 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 0)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 0)), "l"(_tcgen05_cp_desc_1), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_2 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 32)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 8)), "l"(_tcgen05_cp_desc_2), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_3 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 64)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 16)), "l"(_tcgen05_cp_desc_3), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_4 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 96)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 24)), "l"(_tcgen05_cp_desc_4), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_5 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 16384)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 32)), "l"(_tcgen05_cp_desc_5), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_6 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 16416)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 40)), "l"(_tcgen05_cp_desc_6), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_7 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 16448)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 48)), "l"(_tcgen05_cp_desc_7), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_8 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 16480)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 56)), "l"(_tcgen05_cp_desc_8), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_9 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 32768)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 64)), "l"(_tcgen05_cp_desc_9), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_10 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 32800)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 72)), "l"(_tcgen05_cp_desc_10), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_11 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 32832)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 80)), "l"(_tcgen05_cp_desc_11), "r"(_elected_0)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_12 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 32864)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 88)), "l"(_tcgen05_cp_desc_12), "r"(_elected_0)
                            : "memory");
                    }
                    tcgen05_commit_cg1_multicast_leader(k_empty_addr + (mk_stage) * 8, (uint16_t)(3), _elected_0);
                    mk_stage += 1;
                    if (mk_stage == 6) { mk_stage = 0; _phase_k_full ^= 1; }
                    mbarrier_wait(k_full_addr + (mk_stage) * 8, _phase_k_full);
                    tm_qfull = tm_qfull + 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    uint32_t _elected_13 = elect_sync();
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_14 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 0)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 96)), "l"(_tcgen05_cp_desc_14), "r"(_elected_13)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_15 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 32)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 104)), "l"(_tcgen05_cp_desc_15), "r"(_elected_13)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_16 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 64)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 112)), "l"(_tcgen05_cp_desc_16), "r"(_elected_13)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_17 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 96)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(1024)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (2ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 120)), "l"(_tcgen05_cp_desc_17), "r"(_elected_13)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_18 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 16384)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(512)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (4ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 128)), "l"(_tcgen05_cp_desc_18), "r"(_elected_13)
                            : "memory");
                    }
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                    #error "Tcgen05Cp requires Blackwell tcgen05.cp support"
                    #endif
                    {
                        uint64_t _tcgen05_cp_desc_19 = ((((uint64_t)(smem_slot_addr + mk_stage * 49152 + 16416)) & 0x7FFFFULL) >> 4ULL) | (((((uint64_t)(16)) & 0x3FFFFULL) >> 4ULL) << 16ULL) | (((((uint64_t)(512)) & 0x3FFFFULL) >> 4ULL) << 32ULL) | (1ULL << 46ULL) | (4ULL << 61ULL);
                        asm volatile(
                            "{\n\t.reg .pred leader;\n\tsetp.ne.b32 leader, %2, 0;\n\t"
                            "@leader tcgen05.cp.cta_group::1.128x256b [%0], %1;\n\t}\n"
                            :: "r"((uint32_t)(tmem_q + 136)), "l"(_tcgen05_cp_desc_19), "r"(_elected_13)
                            : "memory");
                    }
                    tcgen05_commit_leader(q_tmem_full_addr, _elected_13);
                    tcgen05_commit_cg1_multicast_leader(k_empty_addr + (mk_stage) * 8, (uint16_t)(3), _elected_13);
                    mk_stage += 1;
                    if (mk_stage == 6) { mk_stage = 0; _phase_k_full ^= 1; }
                    mbarrier_wait(q_tmem_full_addr, _phase_q_tmem_full_0);
                    _phase_q_tmem_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #pragma unroll 1
                    for (int t_2 = 0; t_2 < cnt_t_2; t_2++) {
                        mbarrier_wait(k_full_addr + (mk_stage) * 8, _phase_k_full);
                        mbarrier_wait(s_empty_addr, _phase_s_empty);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        unsigned int own_u_0 = ((0 == cta_rank) ? 4 : 0);
                        int _mma_b_lo_0_0 = (((smem_kh_addr) >> 4) & 0x7FFF) + (mk_stage * 6 + own_u_0) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 672137232;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tmem_scratch), "r"(_mma_b_lo_0_0), "r"(tmem_q + 0), "r"(0) : "memory");
                        unsigned int own_u_1 = ((1 == cta_rank) ? 4 : 1);
                        int _mma_b_lo_0_1 = (((smem_kh_addr) >> 4) & 0x7FFF) + (mk_stage * 6 + own_u_1) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 672137232;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tmem_scratch), "r"(_mma_b_lo_0_1), "r"(tmem_q + 32), "r"(1) : "memory");
                        unsigned int own_u_2 = ((0 == cta_rank) ? 5 : 2);
                        int _mma_b_lo_0_2 = (((smem_kh_addr) >> 4) & 0x7FFF) + (mk_stage * 6 + own_u_2) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 672137232;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tmem_scratch), "r"(_mma_b_lo_0_2), "r"(tmem_q + 64), "r"(1) : "memory");
                        unsigned int own_u_3 = ((1 == cta_rank) ? 5 : 3);
                        int _mma_b_lo_0_3 = (((smem_kh_addr) >> 4) & 0x7FFF) + (mk_stage * 6 + own_u_3) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    ""
                    "mov.b32 dhi, 0x40004040;\n\t"
                    "mov.b32 id, 672137232;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_tmem_scratch), "r"(_mma_b_lo_0_3), "r"(tmem_q + 96), "r"(1) : "memory");
                        int _mma_b_lo_1 = (((smem_kh_rope_addr) >> 4) & 0x7FFF) + (mk_stage) * 256;
                        mma_ts_step(tmem_tmem_scratch, tmem_q + 128, _mma_b_lo_1, 0x80004020, 672137232, 1);
                        elect_commit(s_full_addr);
                        _phase_s_empty ^= 1;
                        mk_stage += 1;
                        if (mk_stage == 6) { mk_stage = 0; _phase_k_full ^= 1; }
                        tm_cnt = tm_cnt + 1;
                    }
                    elect_commit(q_done_addr);
                    _phase_q_done_0 ^= 1;
                }
            }
            mbarrier_wait(s_empty_addr, _phase_s_empty);
            _phase_s_empty ^= 1;
            mbarrier_wait(q_done_addr, _phase_q_done_0);
            _phase_q_done_0 ^= 1;
        }
    }
    // ---- Role: load_k_warp ----
    if (warp == 9) {
        { // load_k_warp_main
            unsigned int k_stage = 0;
            unsigned int tk_prev = 0;
            unsigned int tk_empty = 0;
            unsigned int tk_issue = 0;
            unsigned int tk_cnt = 0;
            unsigned int tk_q = 0;
            unsigned int tk_start = 0;
            unsigned int tk_drain = 0;
            unsigned int tk_qfirst = 0;
            unsigned int wk_l = 0;
            unsigned int _phase_work_full_3 = 0;
            unsigned int _phase_k_empty = 1;
            #pragma unroll 1
            for (int seg_3 = seg_lo; seg_3 < seg_hi; seg_3++) {
                mbarrier_wait_cluster_hint(work_full_addr + (wk_l) * 8, _phase_work_full_3, 10000000);
                int cnt_t_3 = (int)cells[wk_l * 4];
                int b_t_3 = (int)cells[wk_l * 4 + 1];
                int s_t_3 = (int)cells[wk_l * 4 + 2];
                int n_t_3 = (int)cells[wk_l * 4 + 3];
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wk_l) * 8), "r"(0) : "memory");
                wk_l += 1;
                if (wk_l == 2) { wk_l = 0; _phase_work_full_3 ^= 1; }
                if (cnt_t_3 < 0) {
                    break;
                }
                int has_work = ((cnt_t_3 > 0) ? 1 : 0);
                #pragma unroll 1
                for (int _g_1 = 0; _g_1 < has_work; _g_1++) {
                    int row0_1 = b_t_3 * seq_q + s_t_3 << heads_log2;
                    int toks_1 = seq_q - s_t_3;
                    int live_1 = ((toks_1 < 128 >> heads_log2) ? toks_1 : 128 >> heads_log2) << heads_log2;
                    int q_row = row0_1 + cta_rank * 64;
                    mbarrier_wait(k_empty_addr + (k_stage) * 8, _phase_k_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(k_full_addr + (k_stage) * 8, 49152);
                        #pragma unroll
                        for (int i = 0; i < 3; i++) {
                            asm volatile(
                                "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                :: "r"(smem_slot_addr + k_stage * 49152 + (unsigned int)(i * 16384 + cta_rank * 8192)), "l"((&tmap_q_latent)), "r"(0), "r"(q_row), "r"(i), "r"(0),
                                   "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                        }
                    }
                    k_stage += 1;
                    if (k_stage == 6) { k_stage = 0; _phase_k_empty ^= 1; }
                    mbarrier_wait(k_empty_addr + (k_stage) * 8, _phase_k_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(k_full_addr + (k_stage) * 8, 24576);
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_slot_addr + k_stage * 49152 + (unsigned int)(cta_rank * 8192)), "l"((&tmap_q_latent)), "r"(0), "r"(q_row), "r"(3), "r"(0),
                               "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                        asm volatile(
                            "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                            " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                            :: "r"(smem_slot_addr + k_stage * 49152 + (unsigned int)(16384 + cta_rank * 4096)), "l"((&tmap_q_rope)), "r"(0), "r"(q_row), "r"(0), "r"(0),
                               "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                    }
                    k_stage += 1;
                    if (k_stage == 6) { k_stage = 0; _phase_k_empty ^= 1; }
                    int pt_base = b_t_3 * page_count;
                    int last_page = (n_t_3 - 1) / 32;
                    int pages = 0;
                    #pragma unroll 1
                    for (int t_3 = 0; t_3 < cnt_t_3; t_3++) {
                        if (t_3 % 16 == 0) {
                            int pg_t = t_3 + lane / 2;
                            int pg_c = ((pg_t < cnt_t_3) ? pg_t : cnt_t_3 - 1);
                            int pg_i = ((0 + pg_c) * 128 + cta_rank * 64 + lane % 2 * 32) / 32;
                            pages = page_table[pt_base + ((pg_i < last_page) ? pg_i : last_page)];
                        }
                        mbarrier_wait(k_empty_addr + (k_stage) * 8, _phase_k_empty);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(k_full_addr + (k_stage) * 8, 53248);
                        }
                        int page_id_0 = __shfl_sync(0xFFFFFFFF, pages, t_3 % 16 * 2);
                        int page_row_0 = cta_rank * 64 % 32;
                        if (elect_sync()) {
                            if (0 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 0), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_0), "r"(0), "r"(page_id_0),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (0 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 32768, (&tmap_c_latent), 0, page_row_0, 0, page_id_0, k_full_addr + (k_stage) * 8);
                            }
                            if (1 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 8192), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_0), "r"(1), "r"(page_id_0),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (1 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 32768, (&tmap_c_latent), 0, page_row_0, 1, page_id_0, k_full_addr + (k_stage) * 8);
                            }
                            if (0 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 16384), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_0), "r"(2), "r"(page_id_0),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (0 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 40960, (&tmap_c_latent), 0, page_row_0, 2, page_id_0, k_full_addr + (k_stage) * 8);
                            }
                            if (1 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 24576), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_0), "r"(3), "r"(page_id_0),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (1 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 40960, (&tmap_c_latent), 0, page_row_0, 3, page_id_0, k_full_addr + (k_stage) * 8);
                            }
                            tma_4d_gmem2smem(smem_kh_rope_addr + k_stage * 4096 + 0, (&tmap_c_rope), 0, page_row_0, 0, page_id_0, k_full_addr + (k_stage) * 8);
                        }
                        int page_id_1 = __shfl_sync(0xFFFFFFFF, pages, t_3 % 16 * 2 + 1);
                        int page_row_1 = (cta_rank * 64 + 32) % 32;
                        if (elect_sync()) {
                            if (0 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 4096), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_1), "r"(0), "r"(page_id_1),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (0 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 36864, (&tmap_c_latent), 0, page_row_1, 0, page_id_1, k_full_addr + (k_stage) * 8);
                            }
                            if (1 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 12288), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_1), "r"(1), "r"(page_id_1),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (1 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 36864, (&tmap_c_latent), 0, page_row_1, 1, page_id_1, k_full_addr + (k_stage) * 8);
                            }
                            if (0 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 20480), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_1), "r"(2), "r"(page_id_1),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (0 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 45056, (&tmap_c_latent), 0, page_row_1, 2, page_id_1, k_full_addr + (k_stage) * 8);
                            }
                            if (1 != cta_rank) {
                                asm volatile(
                                    "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
                                    " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
                                    :: "r"(smem_slot_addr + k_stage * 49152 + 28672), "l"((&tmap_c_latent)), "r"(0), "r"(page_row_1), "r"(3), "r"(page_id_1),
                                       "r"(k_full_addr + (k_stage) * 8), "h"((uint16_t)(3)) : "memory");
                            }
                            if (1 == cta_rank) {
                                tma_4d_gmem2smem(smem_slot_addr + k_stage * 49152 + 45056, (&tmap_c_latent), 0, page_row_1, 3, page_id_1, k_full_addr + (k_stage) * 8);
                            }
                            tma_4d_gmem2smem(smem_kh_rope_addr + k_stage * 4096 + 2048, (&tmap_c_rope), 0, page_row_1, 0, page_id_1, k_full_addr + (k_stage) * 8);
                        }
                        k_stage += 1;
                        if (k_stage == 6) { k_stage = 0; _phase_k_empty ^= 1; }
                    }
                    tk_q = tk_q + 1;
                }
            }
            #pragma unroll
            for (int _tail_1 = 0; _tail_1 < 6; _tail_1++) {
                mbarrier_wait(k_empty_addr + (k_stage) * 8, _phase_k_empty);
                k_stage += 1;
                if (k_stage == 6) { k_stage = 0; _phase_k_empty ^= 1; }
            }
        }
    }
    // ---- Role: mma_pv_warp ----
    if (warp == 11) {
        { // mma_pv_warp_main
            unsigned int pk_stage = 0;
            unsigned int pw_stage = 0;
            unsigned int mo_stage = 0;
            unsigned int tp_prev = 0;
            unsigned int tp_pfull = 0;
            unsigned int tp_vfull = 0;
            unsigned int tp_oempty = 0;
            unsigned int tp_issue = 0;
            unsigned int tp_tail = 0;
            unsigned int tp_cnt = 0;
            unsigned int tp_start = 0;
            unsigned int tp_teardown = 0;
            unsigned int tp_dealloc_done = 0;
            unsigned int wk_p = 0;
            unsigned int _phase_work_full_4 = 0;
            unsigned int _phase_p_full = 0;
            unsigned int _phase_k_full_1 = 0;
            unsigned int _phase_o_empty = 1;
            #pragma unroll 1
            for (int seg_4 = seg_lo; seg_4 < seg_hi; seg_4++) {
                mbarrier_wait_cluster_hint(work_full_addr + (wk_p) * 8, _phase_work_full_4, 10000000);
                int cnt_t_4 = (int)cells[wk_p * 4];
                int b_t_4 = (int)cells[wk_p * 4 + 1];
                int s_t_4 = (int)cells[wk_p * 4 + 2];
                int n_t_4 = (int)cells[wk_p * 4 + 3];
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wk_p) * 8), "r"(0) : "memory");
                wk_p += 1;
                if (wk_p == 2) { wk_p = 0; _phase_work_full_4 ^= 1; }
                if (cnt_t_4 < 0) {
                    break;
                }
                int has_work_p = ((cnt_t_4 > 0) ? 1 : 0);
                #pragma unroll 1
                for (int _g_2 = 0; _g_2 < has_work_p; _g_2++) {
                    if (pk_stage + 2 >= 6) { _phase_k_full_1 ^= 1; }
                    pk_stage = (pk_stage + 2) % 6;
                }
                #pragma unroll 1
                for (int t_4 = 0; t_4 < cnt_t_4; t_4++) {
                    mbarrier_wait(p_full_addr + (pw_stage) * 8, _phase_p_full);
                    mbarrier_wait(pq_full_addr + (pw_stage) * 8, _phase_p_full);
                    int pv_init = ((t_4 == 0) ? 1 : 0);
                    mbarrier_wait(k_full_addr + (pk_stage) * 8, _phase_k_full_1);
                    #pragma unroll
                    for (int a_2 = 0; a_2 < 2; a_2++) {
                        mbarrier_wait(o_empty_addr + (mo_stage) * 8, _phase_o_empty);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        #pragma unroll
                        for (int ps_1 = 0; ps_1 < 2; ps_1++) {
                            unsigned int pv_u = ((ps_1 == cta_rank) ? (unsigned int)(4 + a_2) : (unsigned int)(a_2 * 2) + (unsigned int)cta_rank);
                            int _mma_b_lo_2 = ((((smem_kv_addr) >> 4) & 0x7FFF) | 0x2000000) + (pk_stage * 6 + pv_u) * 512;
                            mma_ts_step((tmem_tmem_scratch + (128 + a_2 * 128)), tmem_p + pw_stage * 32 + (unsigned int)(ps_1 * 16), _mma_b_lo_2, 0x40004040, 673251344, ((((ps_1 == 0) ? pv_init : 0)) ? 0 : 1));
                        }
                        elect_commit(o_full_addr + (mo_stage) * 8);
                        mo_stage += 1;
                        if (mo_stage == 2) { mo_stage = 0; _phase_o_empty ^= 1; }
                    }
                    elect_commit_cg1_multicast(k_empty_addr + (pk_stage) * 8, (uint16_t)(3));
                    pk_stage += 1;
                    if (pk_stage == 6) { pk_stage = 0; _phase_k_full_1 ^= 1; }
                    elect_commit(p_empty_addr + (pw_stage) * 8);
                    tp_cnt = tp_cnt + 1;
                    pw_stage += 1;
                    if (pw_stage == 2) { pw_stage = 0; _phase_p_full ^= 1; }
                }
            }
            #pragma unroll
            for (int _tail_2 = 0; _tail_2 < 2; _tail_2++) {
                mbarrier_wait(o_empty_addr + (mo_stage) * 8, _phase_o_empty);
                mo_stage += 1;
                if (mo_stage == 2) { mo_stage = 0; _phase_o_empty ^= 1; }
            }
            asm volatile("tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(576));
        }
    }
    // ---- Role: merge_warp ----
    if (warp == 10) {
        { // merge_warp_main
            unsigned int wk_w = 0;
            int n_seg = seg_hi - 1;
            unsigned int _phase_work_empty = 1;
            if (cta_rank == 0) {
                if (elect_sync()) {
                    #pragma unroll 1
                    for (int _it = 0; _it < seg_hi; _it++) {
                        mbarrier_wait_cluster_hint(work_empty_addr + (wk_w) * 8, _phase_work_empty, 10000000);
                        unsigned int tk = atomicAdd(part_flag, 1);
                        int w_cnt = -1;
                        int w_b = 0;
                        int w_s = 0;
                        int w_n = 0;
                        if (tk < (unsigned int)n_seg) {
                            int row = (int)tk * 8;
                            int b_idx = plan[row];
                            int s_idx = plan[row + 1] << 7 - heads_log2;
                            int k_lo = plan[row + 2];
                            int cnt_plan = plan[row + 3];
                            int nparts = plan[row + 4];
                            int part = plan[row + 5];
                            int pslot = plan[row + 6];
                            int seqlen_b = cache_seqs[b_idx];
                            int tok_end = s_idx + (128 >> heads_log2);
                            int last_tok = ((tok_end < seq_q) ? tok_end : seq_q) - 1;
                            int keys_b = seqlen_b - (seq_q - 1) + last_tok;
                            int need_t = (keys_b + 127) / 128;
                            int need_b = ((need_t > 1) ? need_t : 1);
                            int left = need_b - k_lo;
                            int cnt_left = ((left > 0) ? left : 0);
                            int cnt = ((cnt_left < cnt_plan) ? cnt_left : cnt_plan);
                            w_cnt = cnt;
                            w_b = b_idx;
                            w_s = s_idx;
                            w_n = seqlen_b;
                        }
                        asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(cells_addr + wk_w * 16), "r"((unsigned int)w_cnt), "r"((unsigned int)w_b), "r"((unsigned int)w_s), "r"((unsigned int)w_n) : "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (wk_w) * 8), "r"(1), "r"((uint32_t)(16)) : "memory");
                        uint32_t _cluster_mapa_0_1;
                        asm volatile(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_cluster_mapa_0_1) : "r"(cells_addr + wk_w * 16), "r"(1));
                        uint32_t _mbar_peer_1;
                        asm(
                            "mapa.shared::cluster.u32 %0, %1, %2;"
                            : "=r"(_mbar_peer_1) : "r"(work_full_addr + (wk_w) * 8), "r"(1));
                        asm volatile(
                            "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                            :: "r"(_cluster_mapa_0_1), "r"((unsigned int)w_cnt), "r"((unsigned int)w_b), "r"((unsigned int)w_s), "r"((unsigned int)w_n), "r"(_mbar_peer_1) : "memory");
                        mbarrier_arrive(work_full_addr + (wk_w) * 8);
                        wk_w += 1;
                        if (wk_w == 2) { wk_w = 0; _phase_work_empty ^= 1; }
                        if (tk >= (unsigned int)n_seg) {
                            if (tk == (unsigned int)n_seg + (unsigned int)num_clusters - 1) {
                                *(reinterpret_cast<unsigned int*>(part_flag) + (0)) = 0;
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    // ---- Role: softmax_g1 ----
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
        { // softmax_g1_main
            unsigned int pq = 0;
            int peer_c = 1 - cta_rank;
            const int lane_row_c_1 = warp % 4 * 32;
            int gtid_c_1 = lane_row_c_1 + lane;
            int pend_c = 0;
            unsigned int wk_g = 0;
            unsigned int _phase_work_full_5 = 0;
            unsigned int _phase_pp_full = 0;
            unsigned int _phase_p_empty_1 = 1;
            #pragma unroll 1
            for (int seg_5 = seg_lo; seg_5 < seg_hi; seg_5++) {
                mbarrier_wait_cluster_hint(work_full_addr + (wk_g) * 8, _phase_work_full_5, 10000000);
                int cnt_t_5 = (int)cells[wk_g * 4];
                int b_t_5 = (int)cells[wk_g * 4 + 1];
                int s_t_5 = (int)cells[wk_g * 4 + 2];
                int n_t_5 = (int)cells[wk_g * 4 + 3];
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (wk_g) * 8), "r"(0) : "memory");
                wk_g += 1;
                if (wk_g == 2) { wk_g = 0; _phase_work_full_5 ^= 1; }
                if (cnt_t_5 < 0) {
                    break;
                }
                #pragma unroll 1
                for (int t_5 = 0; t_5 < cnt_t_5; t_5++) {
                    if (pend_c == 1) {
                        __syncwarp();
                        if (elect_sync()) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b32 remAddr32;\n\t"
                                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                                "}"
                                :: "r"(pr_empty_addr), "r"(peer_c) : "memory");
                        }
                        pend_c = 0;
                    }
                    if (warp % 4 == 0) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(pp_full_addr, 8192);
                        }
                    }
                    mbarrier_wait_cluster_hint(pp_full_addr, _phase_pp_full, 10000000);
                    alignas(8) unsigned int pr[16];
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&pr[0])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(0) + 3]))
                        : "r"(smem_pr_addr + (unsigned int)(gtid_c_1 * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&pr[4])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(4) + 3]))
                        : "r"(smem_pr_addr + (unsigned int)(2048 + gtid_c_1 * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&pr[8])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(8) + 3]))
                        : "r"(smem_pr_addr + (unsigned int)(4096 + gtid_c_1 * 16)));
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(*reinterpret_cast<uint32_t*>(&pr[12])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&pr[(12) + 3]))
                        : "r"(smem_pr_addr + (unsigned int)(6144 + gtid_c_1 * 16)));
                    mbarrier_wait(p_empty_addr + (pq) * 8, _phase_p_empty_1);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x16.b32"
                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                        :: "r"(taddr + 64 + pq * 32 + (unsigned int)(peer_c * 16) + (unsigned int)(lane_row_c_1 << 16)), "r"(*reinterpret_cast<const uint32_t*>(&pr[0])), "r"(*reinterpret_cast<const uint32_t*>(&pr[1])), "r"(*reinterpret_cast<const uint32_t*>(&pr[2])), "r"(*reinterpret_cast<const uint32_t*>(&pr[3])), "r"(*reinterpret_cast<const uint32_t*>(&pr[4])), "r"(*reinterpret_cast<const uint32_t*>(&pr[5])), "r"(*reinterpret_cast<const uint32_t*>(&pr[6])), "r"(*reinterpret_cast<const uint32_t*>(&pr[7])), "r"(*reinterpret_cast<const uint32_t*>(&pr[8])), "r"(*reinterpret_cast<const uint32_t*>(&pr[9])), "r"(*reinterpret_cast<const uint32_t*>(&pr[10])), "r"(*reinterpret_cast<const uint32_t*>(&pr[11])), "r"(*reinterpret_cast<const uint32_t*>(&pr[12])), "r"(*reinterpret_cast<const uint32_t*>(&pr[13])), "r"(*reinterpret_cast<const uint32_t*>(&pr[14])), "r"(*reinterpret_cast<const uint32_t*>(&pr[15])));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    __syncwarp();
                    if (t_5 + 1 < cnt_t_5) {
                        if (elect_sync()) {
                            asm volatile(
                                "{\n\t"
                                ".reg .b32 remAddr32;\n\t"
                                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                                "}"
                                :: "r"(pr_empty_addr), "r"(peer_c) : "memory");
                        }
                    }
                    if (t_5 + 1 == cnt_t_5) {
                        pend_c = 1;
                    }
                    _phase_pp_full ^= 1;
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(pq_full_addr + (pq) * 8);
                    pq += 1;
                    if (pq == 2) { pq = 0; _phase_p_empty_1 ^= 1; }
                }
            }
            #pragma unroll
            for (int _tail_3 = 0; _tail_3 < 2; _tail_3++) {
                mbarrier_wait(p_empty_addr + (pq) * 8, _phase_p_empty_1);
                pq += 1;
                if (pq == 2) { pq = 0; _phase_p_empty_1 ^= 1; }
            }
        }
    }

    // Kernel teardown ops
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // Cleanup
}

} // extern "C"
