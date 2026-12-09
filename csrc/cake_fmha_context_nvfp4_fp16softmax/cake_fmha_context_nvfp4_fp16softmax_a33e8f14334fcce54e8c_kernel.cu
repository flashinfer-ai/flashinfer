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

#define IS_CAUSAL 0
#define HG 4
#define HEAD_DIM 128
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

__device__ __forceinline__ void mbarrier_wait_hint(
        int mbar_addr, int phase, uint32_t suspend_time_hint) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        ".reg .u32 WAIT_ADDR;\n\t"
        "mov.u32 WAIT_ADDR, %0;\n\t"
        "LAB_WAIT_HINT:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
        " P1, [WAIT_ADDR], %1, %2;\n\t"
        "@P1 bra.uni DONE_HINT;\n\t"
        "bra.uni LAB_WAIT_HINT;\n\t"
        "DONE_HINT:\n\t"
        "}\n"
        :: "r"(mbar_addr), "r"(phase), "r"(suspend_time_hint) : "memory");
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


__device__ __forceinline__ void tmem_st_x32(int tmem_addr, uint32_t* src) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32"
        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8,"
        "  %9, %10, %11, %12, %13, %14, %15, %16,"
        "  %17, %18, %19, %20, %21, %22, %23, %24,"
        "  %25, %26, %27, %28, %29, %30, %31, %32};"
        :: "r"(tmem_addr),
           "r"(src[0]),  "r"(src[1]),  "r"(src[2]),  "r"(src[3]),
           "r"(src[4]),  "r"(src[5]),  "r"(src[6]),  "r"(src[7]),
           "r"(src[8]),  "r"(src[9]),  "r"(src[10]), "r"(src[11]),
           "r"(src[12]), "r"(src[13]), "r"(src[14]), "r"(src[15]),
           "r"(src[16]), "r"(src[17]), "r"(src[18]), "r"(src[19]),
           "r"(src[20]), "r"(src[21]), "r"(src[22]), "r"(src[23]),
           "r"(src[24]), "r"(src[25]), "r"(src[26]), "r"(src[27]),
           "r"(src[28]), "r"(src[29]), "r"(src[30]), "r"(src[31]));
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




__device__ __forceinline__ float row_max_reduce(float2 acc) {
    return max_noftz(acc.x, acc.y);
}


__device__ __forceinline__ void row_max_x32_accum(const float* sv, float2& acc) {
    #pragma unroll
    for (int j = 0; j < 16; j++) {
        if (j % 2 == 0)
            acc.x = max_noftz(acc.x, max_noftz(sv[j*2], sv[j*2+1]));
        else
            acc.y = max_noftz(acc.y, max_noftz(sv[j*2], sv[j*2+1]));
    }
}


__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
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


__device__ __forceinline__ void tma_4d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
}


__device__ __forceinline__ void tma_store_3d(
    const void *tmap, int x, int y, int z, unsigned smem_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2, %3}], [%4];"
        :: "l"(tmap), "r"(x), "r"(y), "r"(z), "r"(smem_addr) : "memory");
}



__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t val) {
    uint32_t result;
    asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xFFFFFFFF;"
        : "=r"(result) : "r"(val));
    return result;
}

extern "C" {

__global__ __launch_bounds__(640, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_fmha_context_nvfp4_fp16softmax_a33e8f14334fcce54e8c(const __grid_constant__ CUtensorMap Q, const __grid_constant__ CUtensorMap Kc, const __grid_constant__ CUtensorMap Vc, const __grid_constant__ CUtensorMap O, __half* __restrict__ O_ptr, const __grid_constant__ CUtensorMap KS, const __grid_constant__ CUtensorMap VS, float* __restrict__ k_global_scale_ptr, float* __restrict__ v_global_scale_ptr, int* __restrict__ page_table_ptr, int max_pages_per_seq, int* __restrict__ cu_seq_lens_q, int* __restrict__ seq_lens_kv_ptr, int* __restrict__ vw_starts, int* __restrict__ vw_ends, float softmax_scale_log2, int num_heads_q, int num_heads_kv, int heads_per_group, int tiles_qo, float o_scale)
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
    #define q_empty_addr (mbar_base + 16)
    #define kv_full_addr (mbar_base + 32)
    #define kv_empty_addr (mbar_base + 64)
    #define raw_full_addr (mbar_base + 96)
    #define raw_empty_addr (mbar_base + 128)
    #define s_full_addr (mbar_base + 160)
    #define s_empty_addr (mbar_base + 176)
    #define p_full_addr (mbar_base + 192)
    #define pv_done_addr (mbar_base + 208)
    #define corr_sig_addr (mbar_base + 224)
    #define corr_done_addr (mbar_base + 240)
    #define work_full_addr (mbar_base + 256)
    #define work_empty_addr (mbar_base + 272)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    unsigned int* work_response = reinterpret_cast<unsigned int*>(smem_raw + 1024);
    const int work_response_addr = smem + 1024;
    int* page_ids = reinterpret_cast<int*>(smem_raw + 1088);
    const int page_ids_addr = smem + 1088;
    float* sScale = reinterpret_cast<float*>(smem_raw + 2048);
    const int sScale_addr = smem + 2048;
    float* sSum = reinterpret_cast<float*>(smem_raw + 3072);
    const int sSum_addr = smem + 3072;
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 5120);
    const int smem_q_addr = smem + 5120;
    __half* smem_o = reinterpret_cast<__half*>(smem_raw + 37888);
    const int smem_o_addr = smem + 37888;
    uint8_t* smem_k = reinterpret_cast<uint8_t*>(smem_raw + 103424);
    const int smem_k_addr = smem + 103424;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 103424);
    const int smem_v_addr = smem + 103424;
    uint8_t* raw_k = reinterpret_cast<uint8_t*>(smem_raw + 234496);
    const int raw_k_addr = smem + 234496;
    uint8_t* raw_v = reinterpret_cast<uint8_t*>(smem_raw + 242688);
    const int raw_v_addr = smem + 242688;
    uint8_t* raw_ks = reinterpret_cast<uint8_t*>(smem_raw + 250880);
    const int raw_ks_addr = smem + 250880;
    uint8_t* raw_vs = reinterpret_cast<uint8_t*>(smem_raw + 252928);
    const int raw_vs_addr = smem + 252928;

    // Mbarrier init (36 barriers at smem_raw[0..288))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // --- pipeline 'qp' ---
            // q_full: 2 barriers, init_count=2
            mbarrier_init(smem + 0, 2);
            mbarrier_init(smem + 8, 2);
            // q_empty: 2 barriers, init_count=2
            mbarrier_init(smem + 16, 2);
            mbarrier_init(smem + 24, 2);
            // --- pipeline 'kv' ---
            // kv_full: 4 barriers, init_count=256
            mbarrier_init(smem + 32, 256);
            mbarrier_init(smem + 40, 256);
            mbarrier_init(smem + 48, 256);
            mbarrier_init(smem + 56, 256);
            // kv_empty: 4 barriers, init_count=2
            mbarrier_init(smem + 64, 2);
            mbarrier_init(smem + 72, 2);
            mbarrier_init(smem + 80, 2);
            mbarrier_init(smem + 88, 2);
            // --- pipeline 'raw' ---
            // raw_full: 4 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            // raw_empty: 4 barriers, init_count=128
            mbarrier_init(smem + 128, 128);
            mbarrier_init(smem + 136, 128);
            mbarrier_init(smem + 144, 128);
            mbarrier_init(smem + 152, 128);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            // s_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 176, 256);
            mbarrier_init(smem + 184, 256);
            // p_full: 2 barriers, init_count=512
            mbarrier_init(smem + 192, 512);
            mbarrier_init(smem + 200, 512);
            // pv_done: 2 barriers, init_count=1
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            // corr_sig: 2 barriers, init_count=128
            mbarrier_init(smem + 224, 128);
            mbarrier_init(smem + 232, 128);
            // corr_done: 2 barriers, init_count=128
            mbarrier_init(smem + 240, 128);
            mbarrier_init(smem + 248, 128);
            // --- pipeline 'work_pipe' ---
            // work_full: 2 barriers, init_count=1
            mbarrier_init(smem + 256, 1);
            mbarrier_init(smem + 264, 1);
            // work_empty: 2 barriers, init_count=1152
            mbarrier_init(smem + 272, 1152);
            mbarrier_init(smem + 280, 1152);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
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
    const unsigned int tmem_scores_0 = taddr;
    const unsigned int tmem_scores_1 = taddr + 128;
    const unsigned int tmem_probs_0 = taddr;
    const unsigned int tmem_probs_1 = taddr + 128;
    const unsigned int tmem_output_0 = taddr + 256;
    const unsigned int tmem_output_1 = taddr + 384;

    // Kernel post-init ops
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;");
    }

    // ---- Role: softmax ----
    if (warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 176;");
        { // softmax_main
            int _uniform_0 = make_warp_uniform(warp / 4);
            int half = (int)_uniform_0;
            int tmem_s_off = make_warp_uniform(half * 128);
            int row = warp % 4 * 32 + lane;
            unsigned int lane_off = (unsigned int)(warp % 4 * 32 << 16);
            int s_base = taddr + (unsigned int)tmem_s_off + lane_off;
            int blk = 0;
            int obuf = 0;
            unsigned int work_stage = 0;
            int bx = blockIdx.x;
            int by = blockIdx.y;
            int bz = blockIdx.z;
            unsigned int _phase_s_full = 0;
            unsigned int _phase_corr_done = 0;
            unsigned int _phase_work_full = 0;
            #pragma unroll 1
            while (true) {
                int tile_m = bx / 2;
                int hg_tile = tile_m % (heads_per_group / HG);
                int qo_tile = tile_m / (heads_per_group / HG);
                int head_kv = by;
                int batch = bz;
                int seq_off_q = cu_seq_lens_q[batch];
                int seq_len_q = cu_seq_lens_q[batch + 1] - seq_off_q;
                int seq_len_kv = seq_lens_kv_ptr[batch];
                int q0 = qo_tile * 64;
                int visible = seq_len_kv;
                int first_visible = seq_len_kv;
                int num_blocks = (visible + 256 - 1) / 256;
                if (q0 >= seq_len_q || visible <= 0) {
                    num_blocks = 0;
                }
                int n_full = first_visible / 256;
                if (n_full < 0) {
                    n_full = 0;
                }
                int blk0 = 0;
                int n_lead = 0;
                if (num_blocks > 0) {
                    int last_q1 = q0 + 64;
                    if (last_q1 > seq_len_q) {
                        last_q1 = seq_len_q;
                    }
                    int lo_first = vw_starts[seq_off_q + q0];
                    int lo_last = vw_starts[seq_off_q + last_q1 - 1];
                    int hi_first = vw_ends[seq_off_q + q0] + 1;
                    int hi_last = vw_ends[seq_off_q + last_q1 - 1] + 1;
                    if (hi_first > seq_len_kv) {
                        hi_first = seq_len_kv;
                    }
                    if (hi_last > seq_len_kv) {
                        hi_last = seq_len_kv;
                    }
                    blk0 = lo_first / 256;
                    num_blocks = (hi_last + 256 - 1) / 256 - blk0;
                    if (num_blocks < 0) {
                        num_blocks = 0;
                    }
                    n_lead = (lo_last + 256 - 1) / 256 - blk0;
                    n_full = hi_first / 256 - blk0;
                    if (n_lead > num_blocks) {
                        n_lead = num_blocks;
                    }
                    if (n_full > num_blocks) {
                        n_full = num_blocks;
                    }
                    if (n_full < n_lead) {
                        n_full = n_lead;
                    }
                }
                int head_q0 = head_kv * heads_per_group + hg_tile * HG;
                float scale_log2 = softmax_scale_log2 * *k_global_scale_ptr;
                int tok = q0 + cta_rank * 32 + row / HG;
                int row_limit = seq_len_kv;
                int row_start = 0;
                int vw_tok = tok;
                if (vw_tok > seq_len_q - 1) {
                    vw_tok = seq_len_q - 1;
                }
                if (num_blocks > 0) {
                    row_start = vw_starts[seq_off_q + vw_tok];
                    row_limit = vw_ends[seq_off_q + vw_tok] + 1;
                }
                if (row_limit > seq_len_kv) {
                    row_limit = seq_len_kv;
                }
                float row_max_val = -CUDART_INF_F;
                float row_sum_val = 0.0f;
                if (num_blocks > 0) {
                    float sv[128];
                    float red0 = -CUDART_INF_F;
                    mbarrier_wait(s_full_addr + (half) * 8, _phase_s_full);
                    _phase_s_full ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                    #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                    #endif
                    asm volatile(
                        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                        : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(red0)
                        : "r"(s_base));
                    #pragma unroll 1
                    for (int n_iter = 0; n_iter < n_lead; n_iter++) {
                        float tile_max = -CUDART_INF_F;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
                            : "r"(s_base + 32));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95])
                            : "r"(s_base + 64));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127])
                            : "r"(s_base + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int k0 = (blk0 + n_iter) * 256 + half * 128;
                        int lo_c = row_start - k0;
                        int hi_c = row_limit - k0;
                        if (lo_c > 0 || hi_c < 128) {
                            uint32_t _thresh_mask_0;
                            {
                                int _lim_1 = hi_c;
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
                            uint32_t _thresh_mask_2;
                            {
                                int _lim_3 = lo_c;
                                if (_lim_3 <= 0) { _thresh_mask_2 = 0u; }
                                else if (_lim_3 >= 32) { _thresh_mask_2 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_2) : "r"(_lim_3));
                                }
                            }
                            unsigned int keep_0 = _thresh_mask_0 & (_thresh_mask_2 ^ 4294967295u);
                            if (!(keep_0 & (1u << 0))) sv[0] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 1))) sv[1] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 2))) sv[2] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 3))) sv[3] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 4))) sv[4] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 5))) sv[5] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 6))) sv[6] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 7))) sv[7] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 8))) sv[8] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 9))) sv[9] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 10))) sv[10] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 11))) sv[11] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 12))) sv[12] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 13))) sv[13] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 14))) sv[14] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 15))) sv[15] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 16))) sv[16] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 17))) sv[17] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 18))) sv[18] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 19))) sv[19] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 20))) sv[20] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 21))) sv[21] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 22))) sv[22] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 23))) sv[23] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 24))) sv[24] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 25))) sv[25] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 26))) sv[26] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 27))) sv[27] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 28))) sv[28] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 29))) sv[29] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 30))) sv[30] = -CUDART_INF_F;
                            if (!(keep_0 & (1u << 31))) sv[31] = -CUDART_INF_F;
                            uint32_t _thresh_mask_4;
                            {
                                int _lim_5 = hi_c - 32;
                                if (_lim_5 <= 0) { _thresh_mask_4 = 0u; }
                                else if (_lim_5 >= 32) { _thresh_mask_4 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_4) : "r"(_lim_5));
                                }
                            }
                            uint32_t _thresh_mask_6;
                            {
                                int _lim_7 = lo_c - 32;
                                if (_lim_7 <= 0) { _thresh_mask_6 = 0u; }
                                else if (_lim_7 >= 32) { _thresh_mask_6 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_6) : "r"(_lim_7));
                                }
                            }
                            unsigned int keep_1 = _thresh_mask_4 & (_thresh_mask_6 ^ 4294967295u);
                            if (!(keep_1 & (1u << 0))) sv[32] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 1))) sv[33] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 2))) sv[34] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 3))) sv[35] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 4))) sv[36] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 5))) sv[37] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 6))) sv[38] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 7))) sv[39] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 8))) sv[40] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 9))) sv[41] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 10))) sv[42] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 11))) sv[43] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 12))) sv[44] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 13))) sv[45] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 14))) sv[46] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 15))) sv[47] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 16))) sv[48] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 17))) sv[49] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 18))) sv[50] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 19))) sv[51] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 20))) sv[52] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 21))) sv[53] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 22))) sv[54] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 23))) sv[55] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 24))) sv[56] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 25))) sv[57] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 26))) sv[58] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 27))) sv[59] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 28))) sv[60] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 29))) sv[61] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 30))) sv[62] = -CUDART_INF_F;
                            if (!(keep_1 & (1u << 31))) sv[63] = -CUDART_INF_F;
                            uint32_t _thresh_mask_8;
                            {
                                int _lim_9 = hi_c - 64;
                                if (_lim_9 <= 0) { _thresh_mask_8 = 0u; }
                                else if (_lim_9 >= 32) { _thresh_mask_8 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_8) : "r"(_lim_9));
                                }
                            }
                            uint32_t _thresh_mask_10;
                            {
                                int _lim_11 = lo_c - 64;
                                if (_lim_11 <= 0) { _thresh_mask_10 = 0u; }
                                else if (_lim_11 >= 32) { _thresh_mask_10 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_10) : "r"(_lim_11));
                                }
                            }
                            unsigned int keep_2 = _thresh_mask_8 & (_thresh_mask_10 ^ 4294967295u);
                            if (!(keep_2 & (1u << 0))) sv[64] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 1))) sv[65] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 2))) sv[66] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 3))) sv[67] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 4))) sv[68] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 5))) sv[69] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 6))) sv[70] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 7))) sv[71] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 8))) sv[72] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 9))) sv[73] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 10))) sv[74] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 11))) sv[75] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 12))) sv[76] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 13))) sv[77] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 14))) sv[78] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 15))) sv[79] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 16))) sv[80] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 17))) sv[81] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 18))) sv[82] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 19))) sv[83] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 20))) sv[84] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 21))) sv[85] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 22))) sv[86] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 23))) sv[87] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 24))) sv[88] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 25))) sv[89] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 26))) sv[90] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 27))) sv[91] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 28))) sv[92] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 29))) sv[93] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 30))) sv[94] = -CUDART_INF_F;
                            if (!(keep_2 & (1u << 31))) sv[95] = -CUDART_INF_F;
                            uint32_t _thresh_mask_12;
                            {
                                int _lim_13 = hi_c - 96;
                                if (_lim_13 <= 0) { _thresh_mask_12 = 0u; }
                                else if (_lim_13 >= 32) { _thresh_mask_12 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_12) : "r"(_lim_13));
                                }
                            }
                            uint32_t _thresh_mask_14;
                            {
                                int _lim_15 = lo_c - 96;
                                if (_lim_15 <= 0) { _thresh_mask_14 = 0u; }
                                else if (_lim_15 >= 32) { _thresh_mask_14 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_14) : "r"(_lim_15));
                                }
                            }
                            unsigned int keep_3 = _thresh_mask_12 & (_thresh_mask_14 ^ 4294967295u);
                            if (!(keep_3 & (1u << 0))) sv[96] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 1))) sv[97] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 2))) sv[98] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 3))) sv[99] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 4))) sv[100] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 5))) sv[101] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 6))) sv[102] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 7))) sv[103] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 8))) sv[104] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 9))) sv[105] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 10))) sv[106] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 11))) sv[107] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 12))) sv[108] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 13))) sv[109] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 14))) sv[110] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 15))) sv[111] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 16))) sv[112] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 17))) sv[113] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 18))) sv[114] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 19))) sv[115] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 20))) sv[116] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 21))) sv[117] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 22))) sv[118] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 23))) sv[119] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 24))) sv[120] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 25))) sv[121] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 26))) sv[122] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 27))) sv[123] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 28))) sv[124] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 29))) sv[125] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 30))) sv[126] = -CUDART_INF_F;
                            if (!(keep_3 & (1u << 31))) sv[127] = -CUDART_INF_F;
                        }
                        float2 _reg_reduce_max2_17 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_17);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_17);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_17);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_17);
                        float _reg_array_reduce_16 = row_max_reduce(_reg_reduce_max2_17);
                        tile_max = _reg_array_reduce_16;
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        float new_max = fmaxf(tile_max, row_max_val);
                        float new_max_scaled = ((new_max == -CUDART_INF_F) ? 0.0f : new_max) * scale_log2;
                        float acc_scale;
                        float selected_max;
                        float _fma_0 = __fmaf_rn(row_max_val, scale_log2, -new_max_scaled);
                        float moved_scale = approx_exp2(_fma_0);
                        selected_max = ((_fma_0 >= -8.0f) ? row_max_val : new_max);
                        acc_scale = ((_fma_0 >= -8.0f || row_max_val == -CUDART_INF_F) ? 1.0f : moved_scale);
                        new_max_scaled = ((selected_max == -CUDART_INF_F) ? 0.0f : selected_max) * scale_log2;
                        row_max_val = selected_max;
                        sScale[half * 128 + row] = acc_scale;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
                        const float2 _scale2_18 = {scale_log2, scale_log2};
                        #pragma unroll
                        for (int _ls = 0; _ls < 64; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(sv)[_ls], _scale2_18);
                        float neg_scaled_max = -new_max_scaled;
                        unsigned int pw[32];
                        uint32_t _add_f32x2_to_f16x2_19;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_19) : "f"(sv[0]), "f"(sv[1]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_0;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_0) : "r"(_add_f32x2_to_f16x2_19));
                        uint32_t _add_f32x2_to_f16x2_20;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_20) : "f"(sv[2]), "f"(sv[3]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_0;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_0) : "r"(_add_f32x2_to_f16x2_20));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(lo_0));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(hi_0));
                        uint32_t _mov_b32_pack_u16x2_21;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_21) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
                        pw[0] = _mov_b32_pack_u16x2_21;
                        uint32_t _add_f32x2_to_f16x2_24;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_24) : "f"(sv[4]), "f"(sv[5]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_1;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_1) : "r"(_add_f32x2_to_f16x2_24));
                        uint32_t _add_f32x2_to_f16x2_25;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_25) : "f"(sv[6]), "f"(sv[7]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_1;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_1) : "r"(_add_f32x2_to_f16x2_25));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_27;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_27) : "r"(lo_1));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_28;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_28) : "r"(hi_1));
                        uint32_t _mov_b32_pack_u16x2_26;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_26) : "h"(_cvt_satfinite_e4m3x2_f16x2_27), "h"(_cvt_satfinite_e4m3x2_f16x2_28));
                        pw[1] = _mov_b32_pack_u16x2_26;
                        uint32_t even_0;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_0) : "r"(lo_0), "r"(lo_1));
                        uint32_t odd_0;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_0) : "r"(hi_0), "r"(hi_1));
                        uint32_t _add_f32x2_to_f16x2_29;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_29) : "f"(sv[8]), "f"(sv[9]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_2;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_2) : "r"(_add_f32x2_to_f16x2_29));
                        uint32_t _add_f32x2_to_f16x2_30;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_30) : "f"(sv[10]), "f"(sv[11]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_2;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_2) : "r"(_add_f32x2_to_f16x2_30));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_32;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_32) : "r"(lo_2));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_33;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_33) : "r"(hi_2));
                        uint32_t _mov_b32_pack_u16x2_31;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_31) : "h"(_cvt_satfinite_e4m3x2_f16x2_32), "h"(_cvt_satfinite_e4m3x2_f16x2_33));
                        pw[2] = _mov_b32_pack_u16x2_31;
                        uint32_t even_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_1) : "r"(even_0), "r"(lo_2));
                        uint32_t odd_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_1) : "r"(odd_0), "r"(hi_2));
                        uint32_t _add_f32x2_to_f16x2_34;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_34) : "f"(sv[12]), "f"(sv[13]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_3;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_3) : "r"(_add_f32x2_to_f16x2_34));
                        uint32_t _add_f32x2_to_f16x2_35;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_35) : "f"(sv[14]), "f"(sv[15]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_3;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_3) : "r"(_add_f32x2_to_f16x2_35));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_37;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_37) : "r"(lo_3));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_38;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_38) : "r"(hi_3));
                        uint32_t _mov_b32_pack_u16x2_36;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_36) : "h"(_cvt_satfinite_e4m3x2_f16x2_37), "h"(_cvt_satfinite_e4m3x2_f16x2_38));
                        pw[3] = _mov_b32_pack_u16x2_36;
                        uint32_t even_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_2) : "r"(even_1), "r"(lo_3));
                        uint32_t odd_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_2) : "r"(odd_1), "r"(hi_3));
                        uint32_t _add_f32x2_to_f16x2_39;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_39) : "f"(sv[16]), "f"(sv[17]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_4;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_4) : "r"(_add_f32x2_to_f16x2_39));
                        uint32_t _add_f32x2_to_f16x2_40;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_40) : "f"(sv[18]), "f"(sv[19]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_4;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_4) : "r"(_add_f32x2_to_f16x2_40));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_42;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_42) : "r"(lo_4));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_43;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_43) : "r"(hi_4));
                        uint32_t _mov_b32_pack_u16x2_41;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_41) : "h"(_cvt_satfinite_e4m3x2_f16x2_42), "h"(_cvt_satfinite_e4m3x2_f16x2_43));
                        pw[4] = _mov_b32_pack_u16x2_41;
                        uint32_t even_3;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_3) : "r"(even_2), "r"(lo_4));
                        uint32_t odd_3;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_3) : "r"(odd_2), "r"(hi_4));
                        uint32_t _add_f32x2_to_f16x2_44;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_44) : "f"(sv[20]), "f"(sv[21]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_5;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_5) : "r"(_add_f32x2_to_f16x2_44));
                        uint32_t _add_f32x2_to_f16x2_45;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_45) : "f"(sv[22]), "f"(sv[23]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_5;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_5) : "r"(_add_f32x2_to_f16x2_45));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_47;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_47) : "r"(lo_5));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_48;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_48) : "r"(hi_5));
                        uint32_t _mov_b32_pack_u16x2_46;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_46) : "h"(_cvt_satfinite_e4m3x2_f16x2_47), "h"(_cvt_satfinite_e4m3x2_f16x2_48));
                        pw[5] = _mov_b32_pack_u16x2_46;
                        uint32_t even_4;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_4) : "r"(even_3), "r"(lo_5));
                        uint32_t odd_4;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_4) : "r"(odd_3), "r"(hi_5));
                        uint32_t _add_f32x2_to_f16x2_49;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_49) : "f"(sv[24]), "f"(sv[25]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_6;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_6) : "r"(_add_f32x2_to_f16x2_49));
                        uint32_t _add_f32x2_to_f16x2_50;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_50) : "f"(sv[26]), "f"(sv[27]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_6;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_6) : "r"(_add_f32x2_to_f16x2_50));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_52;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_52) : "r"(lo_6));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_53;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_53) : "r"(hi_6));
                        uint32_t _mov_b32_pack_u16x2_51;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_51) : "h"(_cvt_satfinite_e4m3x2_f16x2_52), "h"(_cvt_satfinite_e4m3x2_f16x2_53));
                        pw[6] = _mov_b32_pack_u16x2_51;
                        uint32_t even_5;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_5) : "r"(even_4), "r"(lo_6));
                        uint32_t odd_5;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_5) : "r"(odd_4), "r"(hi_6));
                        uint32_t _add_f32x2_to_f16x2_54;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_54) : "f"(sv[28]), "f"(sv[29]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_7;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_7) : "r"(_add_f32x2_to_f16x2_54));
                        uint32_t _add_f32x2_to_f16x2_55;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_55) : "f"(sv[30]), "f"(sv[31]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_7;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_7) : "r"(_add_f32x2_to_f16x2_55));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_57;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_57) : "r"(lo_7));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_58;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_58) : "r"(hi_7));
                        uint32_t _mov_b32_pack_u16x2_56;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_56) : "h"(_cvt_satfinite_e4m3x2_f16x2_57), "h"(_cvt_satfinite_e4m3x2_f16x2_58));
                        pw[7] = _mov_b32_pack_u16x2_56;
                        uint32_t even_6;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_6) : "r"(even_5), "r"(lo_7));
                        uint32_t odd_6;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_6) : "r"(odd_5), "r"(hi_7));
                        uint32_t _add_f32x2_to_f16x2_59;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_59) : "f"(sv[32]), "f"(sv[33]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_8;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_8) : "r"(_add_f32x2_to_f16x2_59));
                        uint32_t _add_f32x2_to_f16x2_60;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_60) : "f"(sv[34]), "f"(sv[35]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_8;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_8) : "r"(_add_f32x2_to_f16x2_60));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_62;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_62) : "r"(lo_8));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_63;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_63) : "r"(hi_8));
                        uint32_t _mov_b32_pack_u16x2_61;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_61) : "h"(_cvt_satfinite_e4m3x2_f16x2_62), "h"(_cvt_satfinite_e4m3x2_f16x2_63));
                        pw[8] = _mov_b32_pack_u16x2_61;
                        uint32_t even_7;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_7) : "r"(even_6), "r"(lo_8));
                        uint32_t odd_7;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_7) : "r"(odd_6), "r"(hi_8));
                        uint32_t _add_f32x2_to_f16x2_64;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_64) : "f"(sv[36]), "f"(sv[37]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_9;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_9) : "r"(_add_f32x2_to_f16x2_64));
                        uint32_t _add_f32x2_to_f16x2_65;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_65) : "f"(sv[38]), "f"(sv[39]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_9;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_9) : "r"(_add_f32x2_to_f16x2_65));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_67;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_67) : "r"(lo_9));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_68;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_68) : "r"(hi_9));
                        uint32_t _mov_b32_pack_u16x2_66;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_66) : "h"(_cvt_satfinite_e4m3x2_f16x2_67), "h"(_cvt_satfinite_e4m3x2_f16x2_68));
                        pw[9] = _mov_b32_pack_u16x2_66;
                        uint32_t even_8;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_8) : "r"(even_7), "r"(lo_9));
                        uint32_t odd_8;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_8) : "r"(odd_7), "r"(hi_9));
                        uint32_t _add_f32x2_to_f16x2_69;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_69) : "f"(sv[40]), "f"(sv[41]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_10;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_10) : "r"(_add_f32x2_to_f16x2_69));
                        uint32_t _add_f32x2_to_f16x2_70;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_70) : "f"(sv[42]), "f"(sv[43]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_10;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_10) : "r"(_add_f32x2_to_f16x2_70));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_72;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_72) : "r"(lo_10));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_73;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_73) : "r"(hi_10));
                        uint32_t _mov_b32_pack_u16x2_71;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_71) : "h"(_cvt_satfinite_e4m3x2_f16x2_72), "h"(_cvt_satfinite_e4m3x2_f16x2_73));
                        pw[10] = _mov_b32_pack_u16x2_71;
                        uint32_t even_9;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_9) : "r"(even_8), "r"(lo_10));
                        uint32_t odd_9;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_9) : "r"(odd_8), "r"(hi_10));
                        uint32_t _add_f32x2_to_f16x2_74;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_74) : "f"(sv[44]), "f"(sv[45]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_11;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_11) : "r"(_add_f32x2_to_f16x2_74));
                        uint32_t _add_f32x2_to_f16x2_75;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_75) : "f"(sv[46]), "f"(sv[47]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_11;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_11) : "r"(_add_f32x2_to_f16x2_75));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_77;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_77) : "r"(lo_11));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_78;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_78) : "r"(hi_11));
                        uint32_t _mov_b32_pack_u16x2_76;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_76) : "h"(_cvt_satfinite_e4m3x2_f16x2_77), "h"(_cvt_satfinite_e4m3x2_f16x2_78));
                        pw[11] = _mov_b32_pack_u16x2_76;
                        uint32_t even_10;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_10) : "r"(even_9), "r"(lo_11));
                        uint32_t odd_10;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_10) : "r"(odd_9), "r"(hi_11));
                        uint32_t _add_f32x2_to_f16x2_79;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_79) : "f"(sv[48]), "f"(sv[49]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_12;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_12) : "r"(_add_f32x2_to_f16x2_79));
                        uint32_t _add_f32x2_to_f16x2_80;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_80) : "f"(sv[50]), "f"(sv[51]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_12;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_12) : "r"(_add_f32x2_to_f16x2_80));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_82;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_82) : "r"(lo_12));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_83;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_83) : "r"(hi_12));
                        uint32_t _mov_b32_pack_u16x2_81;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_81) : "h"(_cvt_satfinite_e4m3x2_f16x2_82), "h"(_cvt_satfinite_e4m3x2_f16x2_83));
                        pw[12] = _mov_b32_pack_u16x2_81;
                        uint32_t even_11;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_11) : "r"(even_10), "r"(lo_12));
                        uint32_t odd_11;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_11) : "r"(odd_10), "r"(hi_12));
                        uint32_t _add_f32x2_to_f16x2_84;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_84) : "f"(sv[52]), "f"(sv[53]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_13;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_13) : "r"(_add_f32x2_to_f16x2_84));
                        uint32_t _add_f32x2_to_f16x2_85;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_85) : "f"(sv[54]), "f"(sv[55]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_13;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_13) : "r"(_add_f32x2_to_f16x2_85));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_87;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_87) : "r"(lo_13));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_88;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_88) : "r"(hi_13));
                        uint32_t _mov_b32_pack_u16x2_86;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_86) : "h"(_cvt_satfinite_e4m3x2_f16x2_87), "h"(_cvt_satfinite_e4m3x2_f16x2_88));
                        pw[13] = _mov_b32_pack_u16x2_86;
                        uint32_t even_12;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_12) : "r"(even_11), "r"(lo_13));
                        uint32_t odd_12;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_12) : "r"(odd_11), "r"(hi_13));
                        uint32_t _add_f32x2_to_f16x2_89;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_89) : "f"(sv[56]), "f"(sv[57]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_14;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_14) : "r"(_add_f32x2_to_f16x2_89));
                        uint32_t _add_f32x2_to_f16x2_90;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_90) : "f"(sv[58]), "f"(sv[59]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_14;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_14) : "r"(_add_f32x2_to_f16x2_90));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_92;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_92) : "r"(lo_14));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_93;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_93) : "r"(hi_14));
                        uint32_t _mov_b32_pack_u16x2_91;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_91) : "h"(_cvt_satfinite_e4m3x2_f16x2_92), "h"(_cvt_satfinite_e4m3x2_f16x2_93));
                        pw[14] = _mov_b32_pack_u16x2_91;
                        uint32_t even_13;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_13) : "r"(even_12), "r"(lo_14));
                        uint32_t odd_13;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_13) : "r"(odd_12), "r"(hi_14));
                        uint32_t _add_f32x2_to_f16x2_94;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_94) : "f"(sv[60]), "f"(sv[61]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_15;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_15) : "r"(_add_f32x2_to_f16x2_94));
                        uint32_t _add_f32x2_to_f16x2_95;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_95) : "f"(sv[62]), "f"(sv[63]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_15;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_15) : "r"(_add_f32x2_to_f16x2_95));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_97;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_97) : "r"(lo_15));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_98;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_98) : "r"(hi_15));
                        uint32_t _mov_b32_pack_u16x2_96;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_96) : "h"(_cvt_satfinite_e4m3x2_f16x2_97), "h"(_cvt_satfinite_e4m3x2_f16x2_98));
                        pw[15] = _mov_b32_pack_u16x2_96;
                        uint32_t even_14;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_14) : "r"(even_13), "r"(lo_15));
                        uint32_t odd_14;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_14) : "r"(odd_13), "r"(hi_15));
                        uint32_t _add_f32x2_to_f16x2_99;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_99) : "f"(sv[64]), "f"(sv[65]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_16;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_16) : "r"(_add_f32x2_to_f16x2_99));
                        uint32_t _add_f32x2_to_f16x2_100;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_100) : "f"(sv[66]), "f"(sv[67]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_16;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_16) : "r"(_add_f32x2_to_f16x2_100));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_102;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_102) : "r"(lo_16));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_103;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_103) : "r"(hi_16));
                        uint32_t _mov_b32_pack_u16x2_101;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_101) : "h"(_cvt_satfinite_e4m3x2_f16x2_102), "h"(_cvt_satfinite_e4m3x2_f16x2_103));
                        pw[16] = _mov_b32_pack_u16x2_101;
                        uint32_t even_15;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_15) : "r"(even_14), "r"(lo_16));
                        uint32_t odd_15;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_15) : "r"(odd_14), "r"(hi_16));
                        uint32_t _add_f32x2_to_f16x2_104;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_104) : "f"(sv[68]), "f"(sv[69]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_17;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_17) : "r"(_add_f32x2_to_f16x2_104));
                        uint32_t _add_f32x2_to_f16x2_105;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_105) : "f"(sv[70]), "f"(sv[71]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_17;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_17) : "r"(_add_f32x2_to_f16x2_105));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_107;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_107) : "r"(lo_17));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_108;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_108) : "r"(hi_17));
                        uint32_t _mov_b32_pack_u16x2_106;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_106) : "h"(_cvt_satfinite_e4m3x2_f16x2_107), "h"(_cvt_satfinite_e4m3x2_f16x2_108));
                        pw[17] = _mov_b32_pack_u16x2_106;
                        uint32_t even_16;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_16) : "r"(even_15), "r"(lo_17));
                        uint32_t odd_16;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_16) : "r"(odd_15), "r"(hi_17));
                        uint32_t _add_f32x2_to_f16x2_109;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_109) : "f"(sv[72]), "f"(sv[73]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_18;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_18) : "r"(_add_f32x2_to_f16x2_109));
                        uint32_t _add_f32x2_to_f16x2_110;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_110) : "f"(sv[74]), "f"(sv[75]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_18;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_18) : "r"(_add_f32x2_to_f16x2_110));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_112;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_112) : "r"(lo_18));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_113;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_113) : "r"(hi_18));
                        uint32_t _mov_b32_pack_u16x2_111;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_111) : "h"(_cvt_satfinite_e4m3x2_f16x2_112), "h"(_cvt_satfinite_e4m3x2_f16x2_113));
                        pw[18] = _mov_b32_pack_u16x2_111;
                        uint32_t even_17;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_17) : "r"(even_16), "r"(lo_18));
                        uint32_t odd_17;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_17) : "r"(odd_16), "r"(hi_18));
                        uint32_t _add_f32x2_to_f16x2_114;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_114) : "f"(sv[76]), "f"(sv[77]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_19;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_19) : "r"(_add_f32x2_to_f16x2_114));
                        uint32_t _add_f32x2_to_f16x2_115;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_115) : "f"(sv[78]), "f"(sv[79]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_19;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_19) : "r"(_add_f32x2_to_f16x2_115));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_117;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_117) : "r"(lo_19));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_118;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_118) : "r"(hi_19));
                        uint32_t _mov_b32_pack_u16x2_116;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_116) : "h"(_cvt_satfinite_e4m3x2_f16x2_117), "h"(_cvt_satfinite_e4m3x2_f16x2_118));
                        pw[19] = _mov_b32_pack_u16x2_116;
                        uint32_t even_18;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_18) : "r"(even_17), "r"(lo_19));
                        uint32_t odd_18;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_18) : "r"(odd_17), "r"(hi_19));
                        uint32_t _add_f32x2_to_f16x2_119;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_119) : "f"(sv[80]), "f"(sv[81]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_20;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_20) : "r"(_add_f32x2_to_f16x2_119));
                        uint32_t _add_f32x2_to_f16x2_120;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_120) : "f"(sv[82]), "f"(sv[83]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_20;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_20) : "r"(_add_f32x2_to_f16x2_120));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_122;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_122) : "r"(lo_20));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_123;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_123) : "r"(hi_20));
                        uint32_t _mov_b32_pack_u16x2_121;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_121) : "h"(_cvt_satfinite_e4m3x2_f16x2_122), "h"(_cvt_satfinite_e4m3x2_f16x2_123));
                        pw[20] = _mov_b32_pack_u16x2_121;
                        uint32_t even_19;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_19) : "r"(even_18), "r"(lo_20));
                        uint32_t odd_19;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_19) : "r"(odd_18), "r"(hi_20));
                        uint32_t _add_f32x2_to_f16x2_124;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_124) : "f"(sv[84]), "f"(sv[85]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_21;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_21) : "r"(_add_f32x2_to_f16x2_124));
                        uint32_t _add_f32x2_to_f16x2_125;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_125) : "f"(sv[86]), "f"(sv[87]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_21;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_21) : "r"(_add_f32x2_to_f16x2_125));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_127;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_127) : "r"(lo_21));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_128;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_128) : "r"(hi_21));
                        uint32_t _mov_b32_pack_u16x2_126;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_126) : "h"(_cvt_satfinite_e4m3x2_f16x2_127), "h"(_cvt_satfinite_e4m3x2_f16x2_128));
                        pw[21] = _mov_b32_pack_u16x2_126;
                        uint32_t even_20;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_20) : "r"(even_19), "r"(lo_21));
                        uint32_t odd_20;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_20) : "r"(odd_19), "r"(hi_21));
                        uint32_t _add_f32x2_to_f16x2_129;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_129) : "f"(sv[88]), "f"(sv[89]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_22;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_22) : "r"(_add_f32x2_to_f16x2_129));
                        uint32_t _add_f32x2_to_f16x2_130;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_130) : "f"(sv[90]), "f"(sv[91]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_22;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_22) : "r"(_add_f32x2_to_f16x2_130));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_132;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_132) : "r"(lo_22));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_133;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_133) : "r"(hi_22));
                        uint32_t _mov_b32_pack_u16x2_131;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_131) : "h"(_cvt_satfinite_e4m3x2_f16x2_132), "h"(_cvt_satfinite_e4m3x2_f16x2_133));
                        pw[22] = _mov_b32_pack_u16x2_131;
                        uint32_t even_21;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_21) : "r"(even_20), "r"(lo_22));
                        uint32_t odd_21;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_21) : "r"(odd_20), "r"(hi_22));
                        uint32_t _add_f32x2_to_f16x2_134;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_134) : "f"(sv[92]), "f"(sv[93]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_23;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_23) : "r"(_add_f32x2_to_f16x2_134));
                        uint32_t _add_f32x2_to_f16x2_135;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_135) : "f"(sv[94]), "f"(sv[95]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_23;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_23) : "r"(_add_f32x2_to_f16x2_135));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_137;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_137) : "r"(lo_23));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_138;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_138) : "r"(hi_23));
                        uint32_t _mov_b32_pack_u16x2_136;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_136) : "h"(_cvt_satfinite_e4m3x2_f16x2_137), "h"(_cvt_satfinite_e4m3x2_f16x2_138));
                        pw[23] = _mov_b32_pack_u16x2_136;
                        uint32_t even_22;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_22) : "r"(even_21), "r"(lo_23));
                        uint32_t odd_22;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_22) : "r"(odd_21), "r"(hi_23));
                        uint32_t _add_f32x2_to_f16x2_139;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_139) : "f"(sv[96]), "f"(sv[97]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_24;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_24) : "r"(_add_f32x2_to_f16x2_139));
                        uint32_t _add_f32x2_to_f16x2_140;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_140) : "f"(sv[98]), "f"(sv[99]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_24;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_24) : "r"(_add_f32x2_to_f16x2_140));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_142;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_142) : "r"(lo_24));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_143;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_143) : "r"(hi_24));
                        uint32_t _mov_b32_pack_u16x2_141;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_141) : "h"(_cvt_satfinite_e4m3x2_f16x2_142), "h"(_cvt_satfinite_e4m3x2_f16x2_143));
                        pw[24] = _mov_b32_pack_u16x2_141;
                        uint32_t even_23;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_23) : "r"(even_22), "r"(lo_24));
                        uint32_t odd_23;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_23) : "r"(odd_22), "r"(hi_24));
                        uint32_t _add_f32x2_to_f16x2_144;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_144) : "f"(sv[100]), "f"(sv[101]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_25;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_25) : "r"(_add_f32x2_to_f16x2_144));
                        uint32_t _add_f32x2_to_f16x2_145;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_145) : "f"(sv[102]), "f"(sv[103]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_25;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_25) : "r"(_add_f32x2_to_f16x2_145));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_147;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_147) : "r"(lo_25));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_148;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_148) : "r"(hi_25));
                        uint32_t _mov_b32_pack_u16x2_146;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_146) : "h"(_cvt_satfinite_e4m3x2_f16x2_147), "h"(_cvt_satfinite_e4m3x2_f16x2_148));
                        pw[25] = _mov_b32_pack_u16x2_146;
                        uint32_t even_24;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_24) : "r"(even_23), "r"(lo_25));
                        uint32_t odd_24;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_24) : "r"(odd_23), "r"(hi_25));
                        uint32_t _add_f32x2_to_f16x2_149;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_149) : "f"(sv[104]), "f"(sv[105]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_26;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_26) : "r"(_add_f32x2_to_f16x2_149));
                        uint32_t _add_f32x2_to_f16x2_150;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_150) : "f"(sv[106]), "f"(sv[107]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_26;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_26) : "r"(_add_f32x2_to_f16x2_150));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_152;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_152) : "r"(lo_26));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_153;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_153) : "r"(hi_26));
                        uint32_t _mov_b32_pack_u16x2_151;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_151) : "h"(_cvt_satfinite_e4m3x2_f16x2_152), "h"(_cvt_satfinite_e4m3x2_f16x2_153));
                        pw[26] = _mov_b32_pack_u16x2_151;
                        uint32_t even_25;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_25) : "r"(even_24), "r"(lo_26));
                        uint32_t odd_25;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_25) : "r"(odd_24), "r"(hi_26));
                        uint32_t _add_f32x2_to_f16x2_154;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_154) : "f"(sv[108]), "f"(sv[109]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_27;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_27) : "r"(_add_f32x2_to_f16x2_154));
                        uint32_t _add_f32x2_to_f16x2_155;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_155) : "f"(sv[110]), "f"(sv[111]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_27;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_27) : "r"(_add_f32x2_to_f16x2_155));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_157;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_157) : "r"(lo_27));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_158;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_158) : "r"(hi_27));
                        uint32_t _mov_b32_pack_u16x2_156;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_156) : "h"(_cvt_satfinite_e4m3x2_f16x2_157), "h"(_cvt_satfinite_e4m3x2_f16x2_158));
                        pw[27] = _mov_b32_pack_u16x2_156;
                        uint32_t even_26;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_26) : "r"(even_25), "r"(lo_27));
                        uint32_t odd_26;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_26) : "r"(odd_25), "r"(hi_27));
                        uint32_t _add_f32x2_to_f16x2_159;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_159) : "f"(sv[112]), "f"(sv[113]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_28;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_28) : "r"(_add_f32x2_to_f16x2_159));
                        uint32_t _add_f32x2_to_f16x2_160;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_160) : "f"(sv[114]), "f"(sv[115]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_28;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_28) : "r"(_add_f32x2_to_f16x2_160));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_162;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_162) : "r"(lo_28));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_163;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_163) : "r"(hi_28));
                        uint32_t _mov_b32_pack_u16x2_161;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_161) : "h"(_cvt_satfinite_e4m3x2_f16x2_162), "h"(_cvt_satfinite_e4m3x2_f16x2_163));
                        pw[28] = _mov_b32_pack_u16x2_161;
                        uint32_t even_27;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_27) : "r"(even_26), "r"(lo_28));
                        uint32_t odd_27;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_27) : "r"(odd_26), "r"(hi_28));
                        uint32_t _add_f32x2_to_f16x2_164;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_164) : "f"(sv[116]), "f"(sv[117]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_29;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_29) : "r"(_add_f32x2_to_f16x2_164));
                        uint32_t _add_f32x2_to_f16x2_165;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_165) : "f"(sv[118]), "f"(sv[119]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_29;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_29) : "r"(_add_f32x2_to_f16x2_165));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_167;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_167) : "r"(lo_29));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_168;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_168) : "r"(hi_29));
                        uint32_t _mov_b32_pack_u16x2_166;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_166) : "h"(_cvt_satfinite_e4m3x2_f16x2_167), "h"(_cvt_satfinite_e4m3x2_f16x2_168));
                        pw[29] = _mov_b32_pack_u16x2_166;
                        uint32_t even_28;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_28) : "r"(even_27), "r"(lo_29));
                        uint32_t odd_28;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_28) : "r"(odd_27), "r"(hi_29));
                        uint32_t _add_f32x2_to_f16x2_169;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_169) : "f"(sv[120]), "f"(sv[121]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_30;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_30) : "r"(_add_f32x2_to_f16x2_169));
                        uint32_t _add_f32x2_to_f16x2_170;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_170) : "f"(sv[122]), "f"(sv[123]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_30;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_30) : "r"(_add_f32x2_to_f16x2_170));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_172;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_172) : "r"(lo_30));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_173;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_173) : "r"(hi_30));
                        uint32_t _mov_b32_pack_u16x2_171;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_171) : "h"(_cvt_satfinite_e4m3x2_f16x2_172), "h"(_cvt_satfinite_e4m3x2_f16x2_173));
                        pw[30] = _mov_b32_pack_u16x2_171;
                        uint32_t even_29;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_29) : "r"(even_28), "r"(lo_30));
                        uint32_t odd_29;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_29) : "r"(odd_28), "r"(hi_30));
                        uint32_t _add_f32x2_to_f16x2_174;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_174) : "f"(sv[124]), "f"(sv[125]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t lo_31;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_31) : "r"(_add_f32x2_to_f16x2_174));
                        uint32_t _add_f32x2_to_f16x2_175;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_175) : "f"(sv[126]), "f"(sv[127]), "f"(neg_scaled_max), "f"(neg_scaled_max));
                        uint32_t hi_31;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_31) : "r"(_add_f32x2_to_f16x2_175));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_177;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_177) : "r"(lo_31));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_178;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_178) : "r"(hi_31));
                        uint32_t _mov_b32_pack_u16x2_176;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_176) : "h"(_cvt_satfinite_e4m3x2_f16x2_177), "h"(_cvt_satfinite_e4m3x2_f16x2_178));
                        pw[31] = _mov_b32_pack_u16x2_176;
                        uint32_t even_30;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_30) : "r"(even_29), "r"(lo_31));
                        uint32_t odd_30;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_30) : "r"(odd_29), "r"(hi_31));
                        uint32_t both;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(both) : "r"(even_30), "r"(odd_30));
                        float _cvt_f32_f16_179;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_179) : "h"((uint16_t)(both & 65535)));
                        float _cvt_f32_f16_180;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_180) : "h"((uint16_t)(both >> 16)));
                        float block_sum = _cvt_f32_f16_179 + _cvt_f32_f16_180;
                        row_sum_val = __fmaf_rn(row_sum_val, acc_scale, block_sum);
                        if (n_iter + 1 < num_blocks) {
                            mbarrier_wait(s_full_addr + (half) * 8, _phase_s_full);
                            _phase_s_full ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                            #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                            #endif
                            asm volatile(
                                "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(red0)
                                : "r"(s_base));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                        }
                        mbarrier_wait(corr_done_addr + (half) * 8, _phase_corr_done);
                        _phase_corr_done ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        tmem_st_x32(s_base, pw);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        blk += 1;
                        row_max_val = row_max_val;
                        row_sum_val = row_sum_val;
                    }
                    #pragma unroll 1
                    for (int n_iter_1 = n_lead; n_iter_1 < n_full; n_iter_1++) {
                        float tile_max_1 = -CUDART_INF_F;
                        float red1 = -CUDART_INF_F;
                        float red2 = -CUDART_INF_F;
                        float red3 = -CUDART_INF_F;
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
                        asm volatile(
                            "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63]), "=f"(red1)
                            : "r"(s_base + 32));
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
                        asm volatile(
                            "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95]), "=f"(red2)
                            : "r"(s_base + 64));
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
                        asm volatile(
                            "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                            : "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127]), "=f"(red3)
                            : "r"(s_base + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        tile_max_1 = fmaxf(fmaxf(red0, red1), fmaxf(red2, red3));
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        float new_max_1 = fmaxf(tile_max_1, row_max_val);
                        float new_max_scaled_1 = ((new_max_1 == -CUDART_INF_F) ? 0.0f : new_max_1) * scale_log2;
                        float acc_scale_1;
                        float selected_max_1;
                        float _fma_0_1 = __fmaf_rn(row_max_val, scale_log2, -new_max_scaled_1);
                        float moved_scale_1 = approx_exp2(_fma_0_1);
                        selected_max_1 = ((_fma_0_1 >= -8.0f) ? row_max_val : new_max_1);
                        acc_scale_1 = ((_fma_0_1 >= -8.0f || row_max_val == -CUDART_INF_F) ? 1.0f : moved_scale_1);
                        new_max_scaled_1 = ((selected_max_1 == -CUDART_INF_F) ? 0.0f : selected_max_1) * scale_log2;
                        row_max_val = selected_max_1;
                        sScale[half * 128 + row] = acc_scale_1;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
                        const float2 _scale2_181 = {scale_log2, scale_log2};
                        #pragma unroll
                        for (int _ls = 0; _ls < 64; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(sv)[_ls], _scale2_181);
                        float neg_scaled_max_1 = -new_max_scaled_1;
                        unsigned int pw_1[32];
                        uint32_t _add_f32x2_to_f16x2_182;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_182) : "f"(sv[0]), "f"(sv[1]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_32;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_32) : "r"(_add_f32x2_to_f16x2_182));
                        uint32_t _add_f32x2_to_f16x2_183;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_183) : "f"(sv[2]), "f"(sv[3]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_32;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_32) : "r"(_add_f32x2_to_f16x2_183));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_185;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_185) : "r"(lo_32));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_186;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_186) : "r"(hi_32));
                        uint32_t _mov_b32_pack_u16x2_184;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_184) : "h"(_cvt_satfinite_e4m3x2_f16x2_185), "h"(_cvt_satfinite_e4m3x2_f16x2_186));
                        pw_1[0] = _mov_b32_pack_u16x2_184;
                        uint32_t _add_f32x2_to_f16x2_187;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_187) : "f"(sv[4]), "f"(sv[5]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_33;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_33) : "r"(_add_f32x2_to_f16x2_187));
                        uint32_t _add_f32x2_to_f16x2_188;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_188) : "f"(sv[6]), "f"(sv[7]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_33;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_33) : "r"(_add_f32x2_to_f16x2_188));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_190;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_190) : "r"(lo_33));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_191;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_191) : "r"(hi_33));
                        uint32_t _mov_b32_pack_u16x2_189;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_189) : "h"(_cvt_satfinite_e4m3x2_f16x2_190), "h"(_cvt_satfinite_e4m3x2_f16x2_191));
                        pw_1[1] = _mov_b32_pack_u16x2_189;
                        uint32_t even_31;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_31) : "r"(lo_32), "r"(lo_33));
                        uint32_t odd_31;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_31) : "r"(hi_32), "r"(hi_33));
                        uint32_t _add_f32x2_to_f16x2_192;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_192) : "f"(sv[8]), "f"(sv[9]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_34;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_34) : "r"(_add_f32x2_to_f16x2_192));
                        uint32_t _add_f32x2_to_f16x2_193;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_193) : "f"(sv[10]), "f"(sv[11]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_34;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_34) : "r"(_add_f32x2_to_f16x2_193));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_195;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_195) : "r"(lo_34));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_196;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_196) : "r"(hi_34));
                        uint32_t _mov_b32_pack_u16x2_194;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_194) : "h"(_cvt_satfinite_e4m3x2_f16x2_195), "h"(_cvt_satfinite_e4m3x2_f16x2_196));
                        pw_1[2] = _mov_b32_pack_u16x2_194;
                        uint32_t even_32;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_32) : "r"(even_31), "r"(lo_34));
                        uint32_t odd_32;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_32) : "r"(odd_31), "r"(hi_34));
                        uint32_t _add_f32x2_to_f16x2_197;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_197) : "f"(sv[12]), "f"(sv[13]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_35;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_35) : "r"(_add_f32x2_to_f16x2_197));
                        uint32_t _add_f32x2_to_f16x2_198;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_198) : "f"(sv[14]), "f"(sv[15]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_35;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_35) : "r"(_add_f32x2_to_f16x2_198));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_200;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_200) : "r"(lo_35));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_201;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_201) : "r"(hi_35));
                        uint32_t _mov_b32_pack_u16x2_199;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_199) : "h"(_cvt_satfinite_e4m3x2_f16x2_200), "h"(_cvt_satfinite_e4m3x2_f16x2_201));
                        pw_1[3] = _mov_b32_pack_u16x2_199;
                        uint32_t even_33;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_33) : "r"(even_32), "r"(lo_35));
                        uint32_t odd_33;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_33) : "r"(odd_32), "r"(hi_35));
                        uint32_t _add_f32x2_to_f16x2_202;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_202) : "f"(sv[16]), "f"(sv[17]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_36;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_36) : "r"(_add_f32x2_to_f16x2_202));
                        uint32_t _add_f32x2_to_f16x2_203;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_203) : "f"(sv[18]), "f"(sv[19]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_36;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_36) : "r"(_add_f32x2_to_f16x2_203));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_205;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_205) : "r"(lo_36));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_206;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_206) : "r"(hi_36));
                        uint32_t _mov_b32_pack_u16x2_204;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_204) : "h"(_cvt_satfinite_e4m3x2_f16x2_205), "h"(_cvt_satfinite_e4m3x2_f16x2_206));
                        pw_1[4] = _mov_b32_pack_u16x2_204;
                        uint32_t even_34;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_34) : "r"(even_33), "r"(lo_36));
                        uint32_t odd_34;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_34) : "r"(odd_33), "r"(hi_36));
                        uint32_t _add_f32x2_to_f16x2_207;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_207) : "f"(sv[20]), "f"(sv[21]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_37;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_37) : "r"(_add_f32x2_to_f16x2_207));
                        uint32_t _add_f32x2_to_f16x2_208;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_208) : "f"(sv[22]), "f"(sv[23]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_37;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_37) : "r"(_add_f32x2_to_f16x2_208));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_210;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_210) : "r"(lo_37));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_211;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_211) : "r"(hi_37));
                        uint32_t _mov_b32_pack_u16x2_209;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_209) : "h"(_cvt_satfinite_e4m3x2_f16x2_210), "h"(_cvt_satfinite_e4m3x2_f16x2_211));
                        pw_1[5] = _mov_b32_pack_u16x2_209;
                        uint32_t even_35;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_35) : "r"(even_34), "r"(lo_37));
                        uint32_t odd_35;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_35) : "r"(odd_34), "r"(hi_37));
                        uint32_t _add_f32x2_to_f16x2_212;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_212) : "f"(sv[24]), "f"(sv[25]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_38;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_38) : "r"(_add_f32x2_to_f16x2_212));
                        uint32_t _add_f32x2_to_f16x2_213;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_213) : "f"(sv[26]), "f"(sv[27]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_38;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_38) : "r"(_add_f32x2_to_f16x2_213));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_215;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_215) : "r"(lo_38));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_216;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_216) : "r"(hi_38));
                        uint32_t _mov_b32_pack_u16x2_214;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_214) : "h"(_cvt_satfinite_e4m3x2_f16x2_215), "h"(_cvt_satfinite_e4m3x2_f16x2_216));
                        pw_1[6] = _mov_b32_pack_u16x2_214;
                        uint32_t even_36;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_36) : "r"(even_35), "r"(lo_38));
                        uint32_t odd_36;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_36) : "r"(odd_35), "r"(hi_38));
                        uint32_t _add_f32x2_to_f16x2_217;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_217) : "f"(sv[28]), "f"(sv[29]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_39;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_39) : "r"(_add_f32x2_to_f16x2_217));
                        uint32_t _add_f32x2_to_f16x2_218;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_218) : "f"(sv[30]), "f"(sv[31]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_39;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_39) : "r"(_add_f32x2_to_f16x2_218));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_220;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_220) : "r"(lo_39));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_221;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_221) : "r"(hi_39));
                        uint32_t _mov_b32_pack_u16x2_219;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_219) : "h"(_cvt_satfinite_e4m3x2_f16x2_220), "h"(_cvt_satfinite_e4m3x2_f16x2_221));
                        pw_1[7] = _mov_b32_pack_u16x2_219;
                        uint32_t even_37;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_37) : "r"(even_36), "r"(lo_39));
                        uint32_t odd_37;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_37) : "r"(odd_36), "r"(hi_39));
                        uint32_t _add_f32x2_to_f16x2_222;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_222) : "f"(sv[32]), "f"(sv[33]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_40;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_40) : "r"(_add_f32x2_to_f16x2_222));
                        uint32_t _add_f32x2_to_f16x2_223;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_223) : "f"(sv[34]), "f"(sv[35]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_40;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_40) : "r"(_add_f32x2_to_f16x2_223));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_225;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_225) : "r"(lo_40));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_226;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_226) : "r"(hi_40));
                        uint32_t _mov_b32_pack_u16x2_224;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_224) : "h"(_cvt_satfinite_e4m3x2_f16x2_225), "h"(_cvt_satfinite_e4m3x2_f16x2_226));
                        pw_1[8] = _mov_b32_pack_u16x2_224;
                        uint32_t even_38;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_38) : "r"(even_37), "r"(lo_40));
                        uint32_t odd_38;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_38) : "r"(odd_37), "r"(hi_40));
                        uint32_t _add_f32x2_to_f16x2_227;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_227) : "f"(sv[36]), "f"(sv[37]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_41;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_41) : "r"(_add_f32x2_to_f16x2_227));
                        uint32_t _add_f32x2_to_f16x2_228;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_228) : "f"(sv[38]), "f"(sv[39]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_41;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_41) : "r"(_add_f32x2_to_f16x2_228));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_230;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_230) : "r"(lo_41));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_231;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_231) : "r"(hi_41));
                        uint32_t _mov_b32_pack_u16x2_229;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_229) : "h"(_cvt_satfinite_e4m3x2_f16x2_230), "h"(_cvt_satfinite_e4m3x2_f16x2_231));
                        pw_1[9] = _mov_b32_pack_u16x2_229;
                        uint32_t even_39;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_39) : "r"(even_38), "r"(lo_41));
                        uint32_t odd_39;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_39) : "r"(odd_38), "r"(hi_41));
                        uint32_t _add_f32x2_to_f16x2_232;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_232) : "f"(sv[40]), "f"(sv[41]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_42;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_42) : "r"(_add_f32x2_to_f16x2_232));
                        uint32_t _add_f32x2_to_f16x2_233;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_233) : "f"(sv[42]), "f"(sv[43]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_42;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_42) : "r"(_add_f32x2_to_f16x2_233));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_235;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_235) : "r"(lo_42));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_236;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_236) : "r"(hi_42));
                        uint32_t _mov_b32_pack_u16x2_234;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_234) : "h"(_cvt_satfinite_e4m3x2_f16x2_235), "h"(_cvt_satfinite_e4m3x2_f16x2_236));
                        pw_1[10] = _mov_b32_pack_u16x2_234;
                        uint32_t even_40;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_40) : "r"(even_39), "r"(lo_42));
                        uint32_t odd_40;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_40) : "r"(odd_39), "r"(hi_42));
                        uint32_t _add_f32x2_to_f16x2_237;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_237) : "f"(sv[44]), "f"(sv[45]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_43;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_43) : "r"(_add_f32x2_to_f16x2_237));
                        uint32_t _add_f32x2_to_f16x2_238;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_238) : "f"(sv[46]), "f"(sv[47]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_43;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_43) : "r"(_add_f32x2_to_f16x2_238));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_240;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_240) : "r"(lo_43));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_241;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_241) : "r"(hi_43));
                        uint32_t _mov_b32_pack_u16x2_239;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_239) : "h"(_cvt_satfinite_e4m3x2_f16x2_240), "h"(_cvt_satfinite_e4m3x2_f16x2_241));
                        pw_1[11] = _mov_b32_pack_u16x2_239;
                        uint32_t even_41;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_41) : "r"(even_40), "r"(lo_43));
                        uint32_t odd_41;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_41) : "r"(odd_40), "r"(hi_43));
                        uint32_t _add_f32x2_to_f16x2_242;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_242) : "f"(sv[48]), "f"(sv[49]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_44;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_44) : "r"(_add_f32x2_to_f16x2_242));
                        uint32_t _add_f32x2_to_f16x2_243;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_243) : "f"(sv[50]), "f"(sv[51]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_44;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_44) : "r"(_add_f32x2_to_f16x2_243));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_245;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_245) : "r"(lo_44));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_246;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_246) : "r"(hi_44));
                        uint32_t _mov_b32_pack_u16x2_244;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_244) : "h"(_cvt_satfinite_e4m3x2_f16x2_245), "h"(_cvt_satfinite_e4m3x2_f16x2_246));
                        pw_1[12] = _mov_b32_pack_u16x2_244;
                        uint32_t even_42;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_42) : "r"(even_41), "r"(lo_44));
                        uint32_t odd_42;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_42) : "r"(odd_41), "r"(hi_44));
                        uint32_t _add_f32x2_to_f16x2_247;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_247) : "f"(sv[52]), "f"(sv[53]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_45;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_45) : "r"(_add_f32x2_to_f16x2_247));
                        uint32_t _add_f32x2_to_f16x2_248;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_248) : "f"(sv[54]), "f"(sv[55]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_45;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_45) : "r"(_add_f32x2_to_f16x2_248));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_250;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_250) : "r"(lo_45));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_251;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_251) : "r"(hi_45));
                        uint32_t _mov_b32_pack_u16x2_249;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_249) : "h"(_cvt_satfinite_e4m3x2_f16x2_250), "h"(_cvt_satfinite_e4m3x2_f16x2_251));
                        pw_1[13] = _mov_b32_pack_u16x2_249;
                        uint32_t even_43;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_43) : "r"(even_42), "r"(lo_45));
                        uint32_t odd_43;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_43) : "r"(odd_42), "r"(hi_45));
                        uint32_t _add_f32x2_to_f16x2_252;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_252) : "f"(sv[56]), "f"(sv[57]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_46;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_46) : "r"(_add_f32x2_to_f16x2_252));
                        uint32_t _add_f32x2_to_f16x2_253;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_253) : "f"(sv[58]), "f"(sv[59]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_46;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_46) : "r"(_add_f32x2_to_f16x2_253));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_255;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_255) : "r"(lo_46));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_256;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_256) : "r"(hi_46));
                        uint32_t _mov_b32_pack_u16x2_254;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_254) : "h"(_cvt_satfinite_e4m3x2_f16x2_255), "h"(_cvt_satfinite_e4m3x2_f16x2_256));
                        pw_1[14] = _mov_b32_pack_u16x2_254;
                        uint32_t even_44;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_44) : "r"(even_43), "r"(lo_46));
                        uint32_t odd_44;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_44) : "r"(odd_43), "r"(hi_46));
                        uint32_t _add_f32x2_to_f16x2_257;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_257) : "f"(sv[60]), "f"(sv[61]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_47;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_47) : "r"(_add_f32x2_to_f16x2_257));
                        uint32_t _add_f32x2_to_f16x2_258;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_258) : "f"(sv[62]), "f"(sv[63]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_47;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_47) : "r"(_add_f32x2_to_f16x2_258));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_260;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_260) : "r"(lo_47));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_261;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_261) : "r"(hi_47));
                        uint32_t _mov_b32_pack_u16x2_259;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_259) : "h"(_cvt_satfinite_e4m3x2_f16x2_260), "h"(_cvt_satfinite_e4m3x2_f16x2_261));
                        pw_1[15] = _mov_b32_pack_u16x2_259;
                        uint32_t even_45;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_45) : "r"(even_44), "r"(lo_47));
                        uint32_t odd_45;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_45) : "r"(odd_44), "r"(hi_47));
                        uint32_t _add_f32x2_to_f16x2_262;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_262) : "f"(sv[64]), "f"(sv[65]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_48;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_48) : "r"(_add_f32x2_to_f16x2_262));
                        uint32_t _add_f32x2_to_f16x2_263;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_263) : "f"(sv[66]), "f"(sv[67]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_48;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_48) : "r"(_add_f32x2_to_f16x2_263));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_265;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_265) : "r"(lo_48));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_266;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_266) : "r"(hi_48));
                        uint32_t _mov_b32_pack_u16x2_264;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_264) : "h"(_cvt_satfinite_e4m3x2_f16x2_265), "h"(_cvt_satfinite_e4m3x2_f16x2_266));
                        pw_1[16] = _mov_b32_pack_u16x2_264;
                        uint32_t even_46;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_46) : "r"(even_45), "r"(lo_48));
                        uint32_t odd_46;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_46) : "r"(odd_45), "r"(hi_48));
                        uint32_t _add_f32x2_to_f16x2_267;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_267) : "f"(sv[68]), "f"(sv[69]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_49;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_49) : "r"(_add_f32x2_to_f16x2_267));
                        uint32_t _add_f32x2_to_f16x2_268;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_268) : "f"(sv[70]), "f"(sv[71]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_49;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_49) : "r"(_add_f32x2_to_f16x2_268));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_270;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_270) : "r"(lo_49));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_271;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_271) : "r"(hi_49));
                        uint32_t _mov_b32_pack_u16x2_269;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_269) : "h"(_cvt_satfinite_e4m3x2_f16x2_270), "h"(_cvt_satfinite_e4m3x2_f16x2_271));
                        pw_1[17] = _mov_b32_pack_u16x2_269;
                        uint32_t even_47;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_47) : "r"(even_46), "r"(lo_49));
                        uint32_t odd_47;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_47) : "r"(odd_46), "r"(hi_49));
                        uint32_t _add_f32x2_to_f16x2_272;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_272) : "f"(sv[72]), "f"(sv[73]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_50;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_50) : "r"(_add_f32x2_to_f16x2_272));
                        uint32_t _add_f32x2_to_f16x2_273;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_273) : "f"(sv[74]), "f"(sv[75]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_50;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_50) : "r"(_add_f32x2_to_f16x2_273));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_275;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_275) : "r"(lo_50));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_276;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_276) : "r"(hi_50));
                        uint32_t _mov_b32_pack_u16x2_274;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_274) : "h"(_cvt_satfinite_e4m3x2_f16x2_275), "h"(_cvt_satfinite_e4m3x2_f16x2_276));
                        pw_1[18] = _mov_b32_pack_u16x2_274;
                        uint32_t even_48;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_48) : "r"(even_47), "r"(lo_50));
                        uint32_t odd_48;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_48) : "r"(odd_47), "r"(hi_50));
                        uint32_t _add_f32x2_to_f16x2_277;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_277) : "f"(sv[76]), "f"(sv[77]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_51;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_51) : "r"(_add_f32x2_to_f16x2_277));
                        uint32_t _add_f32x2_to_f16x2_278;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_278) : "f"(sv[78]), "f"(sv[79]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_51;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_51) : "r"(_add_f32x2_to_f16x2_278));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_280;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_280) : "r"(lo_51));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_281;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_281) : "r"(hi_51));
                        uint32_t _mov_b32_pack_u16x2_279;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_279) : "h"(_cvt_satfinite_e4m3x2_f16x2_280), "h"(_cvt_satfinite_e4m3x2_f16x2_281));
                        pw_1[19] = _mov_b32_pack_u16x2_279;
                        uint32_t even_49;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_49) : "r"(even_48), "r"(lo_51));
                        uint32_t odd_49;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_49) : "r"(odd_48), "r"(hi_51));
                        uint32_t _add_f32x2_to_f16x2_282;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_282) : "f"(sv[80]), "f"(sv[81]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_52;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_52) : "r"(_add_f32x2_to_f16x2_282));
                        uint32_t _add_f32x2_to_f16x2_283;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_283) : "f"(sv[82]), "f"(sv[83]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_52;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_52) : "r"(_add_f32x2_to_f16x2_283));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_285;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_285) : "r"(lo_52));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_286;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_286) : "r"(hi_52));
                        uint32_t _mov_b32_pack_u16x2_284;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_284) : "h"(_cvt_satfinite_e4m3x2_f16x2_285), "h"(_cvt_satfinite_e4m3x2_f16x2_286));
                        pw_1[20] = _mov_b32_pack_u16x2_284;
                        uint32_t even_50;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_50) : "r"(even_49), "r"(lo_52));
                        uint32_t odd_50;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_50) : "r"(odd_49), "r"(hi_52));
                        uint32_t _add_f32x2_to_f16x2_287;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_287) : "f"(sv[84]), "f"(sv[85]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_53;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_53) : "r"(_add_f32x2_to_f16x2_287));
                        uint32_t _add_f32x2_to_f16x2_288;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_288) : "f"(sv[86]), "f"(sv[87]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_53;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_53) : "r"(_add_f32x2_to_f16x2_288));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_290;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_290) : "r"(lo_53));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_291;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_291) : "r"(hi_53));
                        uint32_t _mov_b32_pack_u16x2_289;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_289) : "h"(_cvt_satfinite_e4m3x2_f16x2_290), "h"(_cvt_satfinite_e4m3x2_f16x2_291));
                        pw_1[21] = _mov_b32_pack_u16x2_289;
                        uint32_t even_51;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_51) : "r"(even_50), "r"(lo_53));
                        uint32_t odd_51;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_51) : "r"(odd_50), "r"(hi_53));
                        uint32_t _add_f32x2_to_f16x2_292;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_292) : "f"(sv[88]), "f"(sv[89]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_54;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_54) : "r"(_add_f32x2_to_f16x2_292));
                        uint32_t _add_f32x2_to_f16x2_293;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_293) : "f"(sv[90]), "f"(sv[91]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_54;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_54) : "r"(_add_f32x2_to_f16x2_293));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_295;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_295) : "r"(lo_54));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_296;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_296) : "r"(hi_54));
                        uint32_t _mov_b32_pack_u16x2_294;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_294) : "h"(_cvt_satfinite_e4m3x2_f16x2_295), "h"(_cvt_satfinite_e4m3x2_f16x2_296));
                        pw_1[22] = _mov_b32_pack_u16x2_294;
                        uint32_t even_52;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_52) : "r"(even_51), "r"(lo_54));
                        uint32_t odd_52;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_52) : "r"(odd_51), "r"(hi_54));
                        uint32_t _add_f32x2_to_f16x2_297;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_297) : "f"(sv[92]), "f"(sv[93]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_55;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_55) : "r"(_add_f32x2_to_f16x2_297));
                        uint32_t _add_f32x2_to_f16x2_298;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_298) : "f"(sv[94]), "f"(sv[95]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_55;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_55) : "r"(_add_f32x2_to_f16x2_298));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_300;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_300) : "r"(lo_55));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_301;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_301) : "r"(hi_55));
                        uint32_t _mov_b32_pack_u16x2_299;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_299) : "h"(_cvt_satfinite_e4m3x2_f16x2_300), "h"(_cvt_satfinite_e4m3x2_f16x2_301));
                        pw_1[23] = _mov_b32_pack_u16x2_299;
                        uint32_t even_53;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_53) : "r"(even_52), "r"(lo_55));
                        uint32_t odd_53;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_53) : "r"(odd_52), "r"(hi_55));
                        uint32_t _add_f32x2_to_f16x2_302;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_302) : "f"(sv[96]), "f"(sv[97]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_56;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_56) : "r"(_add_f32x2_to_f16x2_302));
                        uint32_t _add_f32x2_to_f16x2_303;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_303) : "f"(sv[98]), "f"(sv[99]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_56;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_56) : "r"(_add_f32x2_to_f16x2_303));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_305;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_305) : "r"(lo_56));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_306;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_306) : "r"(hi_56));
                        uint32_t _mov_b32_pack_u16x2_304;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_304) : "h"(_cvt_satfinite_e4m3x2_f16x2_305), "h"(_cvt_satfinite_e4m3x2_f16x2_306));
                        pw_1[24] = _mov_b32_pack_u16x2_304;
                        uint32_t even_54;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_54) : "r"(even_53), "r"(lo_56));
                        uint32_t odd_54;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_54) : "r"(odd_53), "r"(hi_56));
                        uint32_t _add_f32x2_to_f16x2_307;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_307) : "f"(sv[100]), "f"(sv[101]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_57;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_57) : "r"(_add_f32x2_to_f16x2_307));
                        uint32_t _add_f32x2_to_f16x2_308;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_308) : "f"(sv[102]), "f"(sv[103]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_57;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_57) : "r"(_add_f32x2_to_f16x2_308));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_310;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_310) : "r"(lo_57));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_311;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_311) : "r"(hi_57));
                        uint32_t _mov_b32_pack_u16x2_309;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_309) : "h"(_cvt_satfinite_e4m3x2_f16x2_310), "h"(_cvt_satfinite_e4m3x2_f16x2_311));
                        pw_1[25] = _mov_b32_pack_u16x2_309;
                        uint32_t even_55;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_55) : "r"(even_54), "r"(lo_57));
                        uint32_t odd_55;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_55) : "r"(odd_54), "r"(hi_57));
                        uint32_t _add_f32x2_to_f16x2_312;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_312) : "f"(sv[104]), "f"(sv[105]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_58;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_58) : "r"(_add_f32x2_to_f16x2_312));
                        uint32_t _add_f32x2_to_f16x2_313;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_313) : "f"(sv[106]), "f"(sv[107]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_58;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_58) : "r"(_add_f32x2_to_f16x2_313));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_315;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_315) : "r"(lo_58));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_316;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_316) : "r"(hi_58));
                        uint32_t _mov_b32_pack_u16x2_314;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_314) : "h"(_cvt_satfinite_e4m3x2_f16x2_315), "h"(_cvt_satfinite_e4m3x2_f16x2_316));
                        pw_1[26] = _mov_b32_pack_u16x2_314;
                        uint32_t even_56;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_56) : "r"(even_55), "r"(lo_58));
                        uint32_t odd_56;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_56) : "r"(odd_55), "r"(hi_58));
                        uint32_t _add_f32x2_to_f16x2_317;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_317) : "f"(sv[108]), "f"(sv[109]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_59;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_59) : "r"(_add_f32x2_to_f16x2_317));
                        uint32_t _add_f32x2_to_f16x2_318;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_318) : "f"(sv[110]), "f"(sv[111]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_59;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_59) : "r"(_add_f32x2_to_f16x2_318));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_320;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_320) : "r"(lo_59));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_321;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_321) : "r"(hi_59));
                        uint32_t _mov_b32_pack_u16x2_319;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_319) : "h"(_cvt_satfinite_e4m3x2_f16x2_320), "h"(_cvt_satfinite_e4m3x2_f16x2_321));
                        pw_1[27] = _mov_b32_pack_u16x2_319;
                        uint32_t even_57;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_57) : "r"(even_56), "r"(lo_59));
                        uint32_t odd_57;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_57) : "r"(odd_56), "r"(hi_59));
                        uint32_t _add_f32x2_to_f16x2_322;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_322) : "f"(sv[112]), "f"(sv[113]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_60;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_60) : "r"(_add_f32x2_to_f16x2_322));
                        uint32_t _add_f32x2_to_f16x2_323;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_323) : "f"(sv[114]), "f"(sv[115]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_60;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_60) : "r"(_add_f32x2_to_f16x2_323));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_325;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_325) : "r"(lo_60));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_326;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_326) : "r"(hi_60));
                        uint32_t _mov_b32_pack_u16x2_324;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_324) : "h"(_cvt_satfinite_e4m3x2_f16x2_325), "h"(_cvt_satfinite_e4m3x2_f16x2_326));
                        pw_1[28] = _mov_b32_pack_u16x2_324;
                        uint32_t even_58;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_58) : "r"(even_57), "r"(lo_60));
                        uint32_t odd_58;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_58) : "r"(odd_57), "r"(hi_60));
                        uint32_t _add_f32x2_to_f16x2_327;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_327) : "f"(sv[116]), "f"(sv[117]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_61;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_61) : "r"(_add_f32x2_to_f16x2_327));
                        uint32_t _add_f32x2_to_f16x2_328;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_328) : "f"(sv[118]), "f"(sv[119]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_61;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_61) : "r"(_add_f32x2_to_f16x2_328));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_330;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_330) : "r"(lo_61));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_331;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_331) : "r"(hi_61));
                        uint32_t _mov_b32_pack_u16x2_329;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_329) : "h"(_cvt_satfinite_e4m3x2_f16x2_330), "h"(_cvt_satfinite_e4m3x2_f16x2_331));
                        pw_1[29] = _mov_b32_pack_u16x2_329;
                        uint32_t even_59;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_59) : "r"(even_58), "r"(lo_61));
                        uint32_t odd_59;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_59) : "r"(odd_58), "r"(hi_61));
                        uint32_t _add_f32x2_to_f16x2_332;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_332) : "f"(sv[120]), "f"(sv[121]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_62;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_62) : "r"(_add_f32x2_to_f16x2_332));
                        uint32_t _add_f32x2_to_f16x2_333;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_333) : "f"(sv[122]), "f"(sv[123]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_62;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_62) : "r"(_add_f32x2_to_f16x2_333));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_335;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_335) : "r"(lo_62));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_336;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_336) : "r"(hi_62));
                        uint32_t _mov_b32_pack_u16x2_334;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_334) : "h"(_cvt_satfinite_e4m3x2_f16x2_335), "h"(_cvt_satfinite_e4m3x2_f16x2_336));
                        pw_1[30] = _mov_b32_pack_u16x2_334;
                        uint32_t even_60;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_60) : "r"(even_59), "r"(lo_62));
                        uint32_t odd_60;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_60) : "r"(odd_59), "r"(hi_62));
                        uint32_t _add_f32x2_to_f16x2_337;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_337) : "f"(sv[124]), "f"(sv[125]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t lo_63;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_63) : "r"(_add_f32x2_to_f16x2_337));
                        uint32_t _add_f32x2_to_f16x2_338;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_338) : "f"(sv[126]), "f"(sv[127]), "f"(neg_scaled_max_1), "f"(neg_scaled_max_1));
                        uint32_t hi_63;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_63) : "r"(_add_f32x2_to_f16x2_338));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_340;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_340) : "r"(lo_63));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_341;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_341) : "r"(hi_63));
                        uint32_t _mov_b32_pack_u16x2_339;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_339) : "h"(_cvt_satfinite_e4m3x2_f16x2_340), "h"(_cvt_satfinite_e4m3x2_f16x2_341));
                        pw_1[31] = _mov_b32_pack_u16x2_339;
                        uint32_t even_61;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_61) : "r"(even_60), "r"(lo_63));
                        uint32_t odd_61;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_61) : "r"(odd_60), "r"(hi_63));
                        uint32_t both_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(both_1) : "r"(even_61), "r"(odd_61));
                        float _cvt_f32_f16_342;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_342) : "h"((uint16_t)(both_1 & 65535)));
                        float _cvt_f32_f16_343;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_343) : "h"((uint16_t)(both_1 >> 16)));
                        float block_sum_1 = _cvt_f32_f16_342 + _cvt_f32_f16_343;
                        row_sum_val = __fmaf_rn(row_sum_val, acc_scale_1, block_sum_1);
                        if (n_iter_1 + 1 < num_blocks) {
                            mbarrier_wait(s_full_addr + (half) * 8, _phase_s_full);
                            _phase_s_full ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                            #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                            #endif
                            asm volatile(
                                "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(red0)
                                : "r"(s_base));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                        }
                        mbarrier_wait(corr_done_addr + (half) * 8, _phase_corr_done);
                        _phase_corr_done ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        tmem_st_x32(s_base, pw_1);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        blk += 1;
                        row_max_val = row_max_val;
                        row_sum_val = row_sum_val;
                    }
                    #pragma unroll 1
                    for (int n_iter_2 = n_full; n_iter_2 < num_blocks; n_iter_2++) {
                        float tile_max_2 = -CUDART_INF_F;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
                            : "r"(s_base + 32));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95])
                            : "r"(s_base + 64));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127])
                            : "r"(s_base + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int k0_1 = (blk0 + n_iter_2) * 256 + half * 128;
                        int lo_c_1 = row_start - k0_1;
                        int hi_c_1 = row_limit - k0_1;
                        if (lo_c_1 > 0 || hi_c_1 < 128) {
                            uint32_t _thresh_mask_344;
                            {
                                int _lim_345 = hi_c_1;
                                if (_lim_345 <= 0) { _thresh_mask_344 = 0u; }
                                else if (_lim_345 >= 32) { _thresh_mask_344 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_344) : "r"(_lim_345));
                                }
                            }
                            uint32_t _thresh_mask_346;
                            {
                                int _lim_347 = lo_c_1;
                                if (_lim_347 <= 0) { _thresh_mask_346 = 0u; }
                                else if (_lim_347 >= 32) { _thresh_mask_346 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_346) : "r"(_lim_347));
                                }
                            }
                            unsigned int keep_4 = _thresh_mask_344 & (_thresh_mask_346 ^ 4294967295u);
                            if (!(keep_4 & (1u << 0))) sv[0] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 1))) sv[1] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 2))) sv[2] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 3))) sv[3] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 4))) sv[4] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 5))) sv[5] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 6))) sv[6] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 7))) sv[7] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 8))) sv[8] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 9))) sv[9] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 10))) sv[10] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 11))) sv[11] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 12))) sv[12] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 13))) sv[13] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 14))) sv[14] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 15))) sv[15] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 16))) sv[16] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 17))) sv[17] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 18))) sv[18] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 19))) sv[19] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 20))) sv[20] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 21))) sv[21] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 22))) sv[22] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 23))) sv[23] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 24))) sv[24] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 25))) sv[25] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 26))) sv[26] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 27))) sv[27] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 28))) sv[28] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 29))) sv[29] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 30))) sv[30] = -CUDART_INF_F;
                            if (!(keep_4 & (1u << 31))) sv[31] = -CUDART_INF_F;
                            uint32_t _thresh_mask_348;
                            {
                                int _lim_349 = hi_c_1 - 32;
                                if (_lim_349 <= 0) { _thresh_mask_348 = 0u; }
                                else if (_lim_349 >= 32) { _thresh_mask_348 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_348) : "r"(_lim_349));
                                }
                            }
                            uint32_t _thresh_mask_350;
                            {
                                int _lim_351 = lo_c_1 - 32;
                                if (_lim_351 <= 0) { _thresh_mask_350 = 0u; }
                                else if (_lim_351 >= 32) { _thresh_mask_350 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_350) : "r"(_lim_351));
                                }
                            }
                            unsigned int keep_5 = _thresh_mask_348 & (_thresh_mask_350 ^ 4294967295u);
                            if (!(keep_5 & (1u << 0))) sv[32] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 1))) sv[33] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 2))) sv[34] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 3))) sv[35] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 4))) sv[36] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 5))) sv[37] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 6))) sv[38] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 7))) sv[39] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 8))) sv[40] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 9))) sv[41] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 10))) sv[42] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 11))) sv[43] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 12))) sv[44] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 13))) sv[45] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 14))) sv[46] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 15))) sv[47] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 16))) sv[48] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 17))) sv[49] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 18))) sv[50] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 19))) sv[51] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 20))) sv[52] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 21))) sv[53] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 22))) sv[54] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 23))) sv[55] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 24))) sv[56] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 25))) sv[57] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 26))) sv[58] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 27))) sv[59] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 28))) sv[60] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 29))) sv[61] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 30))) sv[62] = -CUDART_INF_F;
                            if (!(keep_5 & (1u << 31))) sv[63] = -CUDART_INF_F;
                            uint32_t _thresh_mask_352;
                            {
                                int _lim_353 = hi_c_1 - 64;
                                if (_lim_353 <= 0) { _thresh_mask_352 = 0u; }
                                else if (_lim_353 >= 32) { _thresh_mask_352 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_352) : "r"(_lim_353));
                                }
                            }
                            uint32_t _thresh_mask_354;
                            {
                                int _lim_355 = lo_c_1 - 64;
                                if (_lim_355 <= 0) { _thresh_mask_354 = 0u; }
                                else if (_lim_355 >= 32) { _thresh_mask_354 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_354) : "r"(_lim_355));
                                }
                            }
                            unsigned int keep_6 = _thresh_mask_352 & (_thresh_mask_354 ^ 4294967295u);
                            if (!(keep_6 & (1u << 0))) sv[64] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 1))) sv[65] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 2))) sv[66] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 3))) sv[67] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 4))) sv[68] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 5))) sv[69] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 6))) sv[70] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 7))) sv[71] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 8))) sv[72] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 9))) sv[73] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 10))) sv[74] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 11))) sv[75] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 12))) sv[76] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 13))) sv[77] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 14))) sv[78] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 15))) sv[79] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 16))) sv[80] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 17))) sv[81] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 18))) sv[82] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 19))) sv[83] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 20))) sv[84] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 21))) sv[85] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 22))) sv[86] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 23))) sv[87] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 24))) sv[88] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 25))) sv[89] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 26))) sv[90] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 27))) sv[91] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 28))) sv[92] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 29))) sv[93] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 30))) sv[94] = -CUDART_INF_F;
                            if (!(keep_6 & (1u << 31))) sv[95] = -CUDART_INF_F;
                            uint32_t _thresh_mask_356;
                            {
                                int _lim_357 = hi_c_1 - 96;
                                if (_lim_357 <= 0) { _thresh_mask_356 = 0u; }
                                else if (_lim_357 >= 32) { _thresh_mask_356 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_356) : "r"(_lim_357));
                                }
                            }
                            uint32_t _thresh_mask_358;
                            {
                                int _lim_359 = lo_c_1 - 96;
                                if (_lim_359 <= 0) { _thresh_mask_358 = 0u; }
                                else if (_lim_359 >= 32) { _thresh_mask_358 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_358) : "r"(_lim_359));
                                }
                            }
                            unsigned int keep_7 = _thresh_mask_356 & (_thresh_mask_358 ^ 4294967295u);
                            if (!(keep_7 & (1u << 0))) sv[96] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 1))) sv[97] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 2))) sv[98] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 3))) sv[99] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 4))) sv[100] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 5))) sv[101] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 6))) sv[102] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 7))) sv[103] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 8))) sv[104] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 9))) sv[105] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 10))) sv[106] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 11))) sv[107] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 12))) sv[108] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 13))) sv[109] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 14))) sv[110] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 15))) sv[111] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 16))) sv[112] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 17))) sv[113] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 18))) sv[114] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 19))) sv[115] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 20))) sv[116] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 21))) sv[117] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 22))) sv[118] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 23))) sv[119] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 24))) sv[120] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 25))) sv[121] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 26))) sv[122] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 27))) sv[123] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 28))) sv[124] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 29))) sv[125] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 30))) sv[126] = -CUDART_INF_F;
                            if (!(keep_7 & (1u << 31))) sv[127] = -CUDART_INF_F;
                        }
                        float2 _reg_reduce_max2_361 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_361);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_361);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_361);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_361);
                        float _reg_array_reduce_360 = row_max_reduce(_reg_reduce_max2_361);
                        tile_max_2 = _reg_array_reduce_360;
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        float new_max_2 = fmaxf(tile_max_2, row_max_val);
                        float new_max_scaled_2 = ((new_max_2 == -CUDART_INF_F) ? 0.0f : new_max_2) * scale_log2;
                        float acc_scale_2;
                        float selected_max_2;
                        float _fma_0_2 = __fmaf_rn(row_max_val, scale_log2, -new_max_scaled_2);
                        float moved_scale_2 = approx_exp2(_fma_0_2);
                        selected_max_2 = ((_fma_0_2 >= -8.0f) ? row_max_val : new_max_2);
                        acc_scale_2 = ((_fma_0_2 >= -8.0f || row_max_val == -CUDART_INF_F) ? 1.0f : moved_scale_2);
                        new_max_scaled_2 = ((selected_max_2 == -CUDART_INF_F) ? 0.0f : selected_max_2) * scale_log2;
                        row_max_val = selected_max_2;
                        sScale[half * 128 + row] = acc_scale_2;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
                        const float2 _scale2_362 = {scale_log2, scale_log2};
                        #pragma unroll
                        for (int _ls = 0; _ls < 64; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(sv)[_ls], _scale2_362);
                        float neg_scaled_max_2 = -new_max_scaled_2;
                        unsigned int pw_2[32];
                        uint32_t _add_f32x2_to_f16x2_363;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_363) : "f"(sv[0]), "f"(sv[1]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_64;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_64) : "r"(_add_f32x2_to_f16x2_363));
                        uint32_t _add_f32x2_to_f16x2_364;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_364) : "f"(sv[2]), "f"(sv[3]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_64;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_64) : "r"(_add_f32x2_to_f16x2_364));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_366;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_366) : "r"(lo_64));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_367;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_367) : "r"(hi_64));
                        uint32_t _mov_b32_pack_u16x2_365;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_365) : "h"(_cvt_satfinite_e4m3x2_f16x2_366), "h"(_cvt_satfinite_e4m3x2_f16x2_367));
                        pw_2[0] = _mov_b32_pack_u16x2_365;
                        uint32_t _add_f32x2_to_f16x2_368;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_368) : "f"(sv[4]), "f"(sv[5]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_65;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_65) : "r"(_add_f32x2_to_f16x2_368));
                        uint32_t _add_f32x2_to_f16x2_369;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_369) : "f"(sv[6]), "f"(sv[7]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_65;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_65) : "r"(_add_f32x2_to_f16x2_369));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_371;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_371) : "r"(lo_65));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_372;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_372) : "r"(hi_65));
                        uint32_t _mov_b32_pack_u16x2_370;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_370) : "h"(_cvt_satfinite_e4m3x2_f16x2_371), "h"(_cvt_satfinite_e4m3x2_f16x2_372));
                        pw_2[1] = _mov_b32_pack_u16x2_370;
                        uint32_t even_62;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_62) : "r"(lo_64), "r"(lo_65));
                        uint32_t odd_62;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_62) : "r"(hi_64), "r"(hi_65));
                        uint32_t _add_f32x2_to_f16x2_373;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_373) : "f"(sv[8]), "f"(sv[9]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_66;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_66) : "r"(_add_f32x2_to_f16x2_373));
                        uint32_t _add_f32x2_to_f16x2_374;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_374) : "f"(sv[10]), "f"(sv[11]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_66;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_66) : "r"(_add_f32x2_to_f16x2_374));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_376;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_376) : "r"(lo_66));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_377;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_377) : "r"(hi_66));
                        uint32_t _mov_b32_pack_u16x2_375;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_375) : "h"(_cvt_satfinite_e4m3x2_f16x2_376), "h"(_cvt_satfinite_e4m3x2_f16x2_377));
                        pw_2[2] = _mov_b32_pack_u16x2_375;
                        uint32_t even_63;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_63) : "r"(even_62), "r"(lo_66));
                        uint32_t odd_63;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_63) : "r"(odd_62), "r"(hi_66));
                        uint32_t _add_f32x2_to_f16x2_378;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_378) : "f"(sv[12]), "f"(sv[13]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_67;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_67) : "r"(_add_f32x2_to_f16x2_378));
                        uint32_t _add_f32x2_to_f16x2_379;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_379) : "f"(sv[14]), "f"(sv[15]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_67;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_67) : "r"(_add_f32x2_to_f16x2_379));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_381;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_381) : "r"(lo_67));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_382;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_382) : "r"(hi_67));
                        uint32_t _mov_b32_pack_u16x2_380;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_380) : "h"(_cvt_satfinite_e4m3x2_f16x2_381), "h"(_cvt_satfinite_e4m3x2_f16x2_382));
                        pw_2[3] = _mov_b32_pack_u16x2_380;
                        uint32_t even_64;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_64) : "r"(even_63), "r"(lo_67));
                        uint32_t odd_64;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_64) : "r"(odd_63), "r"(hi_67));
                        uint32_t _add_f32x2_to_f16x2_383;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_383) : "f"(sv[16]), "f"(sv[17]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_68;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_68) : "r"(_add_f32x2_to_f16x2_383));
                        uint32_t _add_f32x2_to_f16x2_384;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_384) : "f"(sv[18]), "f"(sv[19]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_68;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_68) : "r"(_add_f32x2_to_f16x2_384));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_386;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_386) : "r"(lo_68));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_387;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_387) : "r"(hi_68));
                        uint32_t _mov_b32_pack_u16x2_385;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_385) : "h"(_cvt_satfinite_e4m3x2_f16x2_386), "h"(_cvt_satfinite_e4m3x2_f16x2_387));
                        pw_2[4] = _mov_b32_pack_u16x2_385;
                        uint32_t even_65;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_65) : "r"(even_64), "r"(lo_68));
                        uint32_t odd_65;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_65) : "r"(odd_64), "r"(hi_68));
                        uint32_t _add_f32x2_to_f16x2_388;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_388) : "f"(sv[20]), "f"(sv[21]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_69;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_69) : "r"(_add_f32x2_to_f16x2_388));
                        uint32_t _add_f32x2_to_f16x2_389;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_389) : "f"(sv[22]), "f"(sv[23]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_69;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_69) : "r"(_add_f32x2_to_f16x2_389));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_391;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_391) : "r"(lo_69));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_392;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_392) : "r"(hi_69));
                        uint32_t _mov_b32_pack_u16x2_390;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_390) : "h"(_cvt_satfinite_e4m3x2_f16x2_391), "h"(_cvt_satfinite_e4m3x2_f16x2_392));
                        pw_2[5] = _mov_b32_pack_u16x2_390;
                        uint32_t even_66;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_66) : "r"(even_65), "r"(lo_69));
                        uint32_t odd_66;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_66) : "r"(odd_65), "r"(hi_69));
                        uint32_t _add_f32x2_to_f16x2_393;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_393) : "f"(sv[24]), "f"(sv[25]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_70;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_70) : "r"(_add_f32x2_to_f16x2_393));
                        uint32_t _add_f32x2_to_f16x2_394;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_394) : "f"(sv[26]), "f"(sv[27]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_70;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_70) : "r"(_add_f32x2_to_f16x2_394));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_396;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_396) : "r"(lo_70));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_397;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_397) : "r"(hi_70));
                        uint32_t _mov_b32_pack_u16x2_395;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_395) : "h"(_cvt_satfinite_e4m3x2_f16x2_396), "h"(_cvt_satfinite_e4m3x2_f16x2_397));
                        pw_2[6] = _mov_b32_pack_u16x2_395;
                        uint32_t even_67;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_67) : "r"(even_66), "r"(lo_70));
                        uint32_t odd_67;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_67) : "r"(odd_66), "r"(hi_70));
                        uint32_t _add_f32x2_to_f16x2_398;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_398) : "f"(sv[28]), "f"(sv[29]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_71;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_71) : "r"(_add_f32x2_to_f16x2_398));
                        uint32_t _add_f32x2_to_f16x2_399;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_399) : "f"(sv[30]), "f"(sv[31]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_71;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_71) : "r"(_add_f32x2_to_f16x2_399));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_401;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_401) : "r"(lo_71));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_402;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_402) : "r"(hi_71));
                        uint32_t _mov_b32_pack_u16x2_400;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_400) : "h"(_cvt_satfinite_e4m3x2_f16x2_401), "h"(_cvt_satfinite_e4m3x2_f16x2_402));
                        pw_2[7] = _mov_b32_pack_u16x2_400;
                        uint32_t even_68;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_68) : "r"(even_67), "r"(lo_71));
                        uint32_t odd_68;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_68) : "r"(odd_67), "r"(hi_71));
                        uint32_t _add_f32x2_to_f16x2_403;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_403) : "f"(sv[32]), "f"(sv[33]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_72;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_72) : "r"(_add_f32x2_to_f16x2_403));
                        uint32_t _add_f32x2_to_f16x2_404;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_404) : "f"(sv[34]), "f"(sv[35]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_72;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_72) : "r"(_add_f32x2_to_f16x2_404));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_406;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_406) : "r"(lo_72));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_407;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_407) : "r"(hi_72));
                        uint32_t _mov_b32_pack_u16x2_405;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_405) : "h"(_cvt_satfinite_e4m3x2_f16x2_406), "h"(_cvt_satfinite_e4m3x2_f16x2_407));
                        pw_2[8] = _mov_b32_pack_u16x2_405;
                        uint32_t even_69;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_69) : "r"(even_68), "r"(lo_72));
                        uint32_t odd_69;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_69) : "r"(odd_68), "r"(hi_72));
                        uint32_t _add_f32x2_to_f16x2_408;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_408) : "f"(sv[36]), "f"(sv[37]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_73;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_73) : "r"(_add_f32x2_to_f16x2_408));
                        uint32_t _add_f32x2_to_f16x2_409;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_409) : "f"(sv[38]), "f"(sv[39]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_73;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_73) : "r"(_add_f32x2_to_f16x2_409));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_411;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_411) : "r"(lo_73));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_412;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_412) : "r"(hi_73));
                        uint32_t _mov_b32_pack_u16x2_410;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_410) : "h"(_cvt_satfinite_e4m3x2_f16x2_411), "h"(_cvt_satfinite_e4m3x2_f16x2_412));
                        pw_2[9] = _mov_b32_pack_u16x2_410;
                        uint32_t even_70;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_70) : "r"(even_69), "r"(lo_73));
                        uint32_t odd_70;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_70) : "r"(odd_69), "r"(hi_73));
                        uint32_t _add_f32x2_to_f16x2_413;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_413) : "f"(sv[40]), "f"(sv[41]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_74;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_74) : "r"(_add_f32x2_to_f16x2_413));
                        uint32_t _add_f32x2_to_f16x2_414;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_414) : "f"(sv[42]), "f"(sv[43]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_74;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_74) : "r"(_add_f32x2_to_f16x2_414));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_416;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_416) : "r"(lo_74));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_417;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_417) : "r"(hi_74));
                        uint32_t _mov_b32_pack_u16x2_415;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_415) : "h"(_cvt_satfinite_e4m3x2_f16x2_416), "h"(_cvt_satfinite_e4m3x2_f16x2_417));
                        pw_2[10] = _mov_b32_pack_u16x2_415;
                        uint32_t even_71;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_71) : "r"(even_70), "r"(lo_74));
                        uint32_t odd_71;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_71) : "r"(odd_70), "r"(hi_74));
                        uint32_t _add_f32x2_to_f16x2_418;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_418) : "f"(sv[44]), "f"(sv[45]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_75;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_75) : "r"(_add_f32x2_to_f16x2_418));
                        uint32_t _add_f32x2_to_f16x2_419;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_419) : "f"(sv[46]), "f"(sv[47]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_75;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_75) : "r"(_add_f32x2_to_f16x2_419));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_421;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_421) : "r"(lo_75));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_422;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_422) : "r"(hi_75));
                        uint32_t _mov_b32_pack_u16x2_420;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_420) : "h"(_cvt_satfinite_e4m3x2_f16x2_421), "h"(_cvt_satfinite_e4m3x2_f16x2_422));
                        pw_2[11] = _mov_b32_pack_u16x2_420;
                        uint32_t even_72;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_72) : "r"(even_71), "r"(lo_75));
                        uint32_t odd_72;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_72) : "r"(odd_71), "r"(hi_75));
                        uint32_t _add_f32x2_to_f16x2_423;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_423) : "f"(sv[48]), "f"(sv[49]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_76;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_76) : "r"(_add_f32x2_to_f16x2_423));
                        uint32_t _add_f32x2_to_f16x2_424;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_424) : "f"(sv[50]), "f"(sv[51]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_76;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_76) : "r"(_add_f32x2_to_f16x2_424));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_426;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_426) : "r"(lo_76));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_427;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_427) : "r"(hi_76));
                        uint32_t _mov_b32_pack_u16x2_425;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_425) : "h"(_cvt_satfinite_e4m3x2_f16x2_426), "h"(_cvt_satfinite_e4m3x2_f16x2_427));
                        pw_2[12] = _mov_b32_pack_u16x2_425;
                        uint32_t even_73;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_73) : "r"(even_72), "r"(lo_76));
                        uint32_t odd_73;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_73) : "r"(odd_72), "r"(hi_76));
                        uint32_t _add_f32x2_to_f16x2_428;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_428) : "f"(sv[52]), "f"(sv[53]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_77;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_77) : "r"(_add_f32x2_to_f16x2_428));
                        uint32_t _add_f32x2_to_f16x2_429;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_429) : "f"(sv[54]), "f"(sv[55]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_77;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_77) : "r"(_add_f32x2_to_f16x2_429));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_431;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_431) : "r"(lo_77));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_432;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_432) : "r"(hi_77));
                        uint32_t _mov_b32_pack_u16x2_430;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_430) : "h"(_cvt_satfinite_e4m3x2_f16x2_431), "h"(_cvt_satfinite_e4m3x2_f16x2_432));
                        pw_2[13] = _mov_b32_pack_u16x2_430;
                        uint32_t even_74;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_74) : "r"(even_73), "r"(lo_77));
                        uint32_t odd_74;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_74) : "r"(odd_73), "r"(hi_77));
                        uint32_t _add_f32x2_to_f16x2_433;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_433) : "f"(sv[56]), "f"(sv[57]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_78;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_78) : "r"(_add_f32x2_to_f16x2_433));
                        uint32_t _add_f32x2_to_f16x2_434;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_434) : "f"(sv[58]), "f"(sv[59]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_78;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_78) : "r"(_add_f32x2_to_f16x2_434));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_436;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_436) : "r"(lo_78));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_437;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_437) : "r"(hi_78));
                        uint32_t _mov_b32_pack_u16x2_435;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_435) : "h"(_cvt_satfinite_e4m3x2_f16x2_436), "h"(_cvt_satfinite_e4m3x2_f16x2_437));
                        pw_2[14] = _mov_b32_pack_u16x2_435;
                        uint32_t even_75;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_75) : "r"(even_74), "r"(lo_78));
                        uint32_t odd_75;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_75) : "r"(odd_74), "r"(hi_78));
                        uint32_t _add_f32x2_to_f16x2_438;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_438) : "f"(sv[60]), "f"(sv[61]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_79;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_79) : "r"(_add_f32x2_to_f16x2_438));
                        uint32_t _add_f32x2_to_f16x2_439;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_439) : "f"(sv[62]), "f"(sv[63]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_79;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_79) : "r"(_add_f32x2_to_f16x2_439));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_441;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_441) : "r"(lo_79));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_442;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_442) : "r"(hi_79));
                        uint32_t _mov_b32_pack_u16x2_440;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_440) : "h"(_cvt_satfinite_e4m3x2_f16x2_441), "h"(_cvt_satfinite_e4m3x2_f16x2_442));
                        pw_2[15] = _mov_b32_pack_u16x2_440;
                        uint32_t even_76;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_76) : "r"(even_75), "r"(lo_79));
                        uint32_t odd_76;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_76) : "r"(odd_75), "r"(hi_79));
                        uint32_t _add_f32x2_to_f16x2_443;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_443) : "f"(sv[64]), "f"(sv[65]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_80;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_80) : "r"(_add_f32x2_to_f16x2_443));
                        uint32_t _add_f32x2_to_f16x2_444;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_444) : "f"(sv[66]), "f"(sv[67]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_80;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_80) : "r"(_add_f32x2_to_f16x2_444));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_446;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_446) : "r"(lo_80));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_447;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_447) : "r"(hi_80));
                        uint32_t _mov_b32_pack_u16x2_445;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_445) : "h"(_cvt_satfinite_e4m3x2_f16x2_446), "h"(_cvt_satfinite_e4m3x2_f16x2_447));
                        pw_2[16] = _mov_b32_pack_u16x2_445;
                        uint32_t even_77;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_77) : "r"(even_76), "r"(lo_80));
                        uint32_t odd_77;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_77) : "r"(odd_76), "r"(hi_80));
                        uint32_t _add_f32x2_to_f16x2_448;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_448) : "f"(sv[68]), "f"(sv[69]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_81;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_81) : "r"(_add_f32x2_to_f16x2_448));
                        uint32_t _add_f32x2_to_f16x2_449;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_449) : "f"(sv[70]), "f"(sv[71]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_81;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_81) : "r"(_add_f32x2_to_f16x2_449));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_451;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_451) : "r"(lo_81));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_452;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_452) : "r"(hi_81));
                        uint32_t _mov_b32_pack_u16x2_450;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_450) : "h"(_cvt_satfinite_e4m3x2_f16x2_451), "h"(_cvt_satfinite_e4m3x2_f16x2_452));
                        pw_2[17] = _mov_b32_pack_u16x2_450;
                        uint32_t even_78;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_78) : "r"(even_77), "r"(lo_81));
                        uint32_t odd_78;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_78) : "r"(odd_77), "r"(hi_81));
                        uint32_t _add_f32x2_to_f16x2_453;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_453) : "f"(sv[72]), "f"(sv[73]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_82;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_82) : "r"(_add_f32x2_to_f16x2_453));
                        uint32_t _add_f32x2_to_f16x2_454;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_454) : "f"(sv[74]), "f"(sv[75]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_82;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_82) : "r"(_add_f32x2_to_f16x2_454));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_456;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_456) : "r"(lo_82));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_457;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_457) : "r"(hi_82));
                        uint32_t _mov_b32_pack_u16x2_455;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_455) : "h"(_cvt_satfinite_e4m3x2_f16x2_456), "h"(_cvt_satfinite_e4m3x2_f16x2_457));
                        pw_2[18] = _mov_b32_pack_u16x2_455;
                        uint32_t even_79;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_79) : "r"(even_78), "r"(lo_82));
                        uint32_t odd_79;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_79) : "r"(odd_78), "r"(hi_82));
                        uint32_t _add_f32x2_to_f16x2_458;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_458) : "f"(sv[76]), "f"(sv[77]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_83;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_83) : "r"(_add_f32x2_to_f16x2_458));
                        uint32_t _add_f32x2_to_f16x2_459;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_459) : "f"(sv[78]), "f"(sv[79]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_83;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_83) : "r"(_add_f32x2_to_f16x2_459));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_461;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_461) : "r"(lo_83));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_462;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_462) : "r"(hi_83));
                        uint32_t _mov_b32_pack_u16x2_460;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_460) : "h"(_cvt_satfinite_e4m3x2_f16x2_461), "h"(_cvt_satfinite_e4m3x2_f16x2_462));
                        pw_2[19] = _mov_b32_pack_u16x2_460;
                        uint32_t even_80;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_80) : "r"(even_79), "r"(lo_83));
                        uint32_t odd_80;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_80) : "r"(odd_79), "r"(hi_83));
                        uint32_t _add_f32x2_to_f16x2_463;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_463) : "f"(sv[80]), "f"(sv[81]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_84;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_84) : "r"(_add_f32x2_to_f16x2_463));
                        uint32_t _add_f32x2_to_f16x2_464;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_464) : "f"(sv[82]), "f"(sv[83]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_84;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_84) : "r"(_add_f32x2_to_f16x2_464));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_466;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_466) : "r"(lo_84));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_467;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_467) : "r"(hi_84));
                        uint32_t _mov_b32_pack_u16x2_465;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_465) : "h"(_cvt_satfinite_e4m3x2_f16x2_466), "h"(_cvt_satfinite_e4m3x2_f16x2_467));
                        pw_2[20] = _mov_b32_pack_u16x2_465;
                        uint32_t even_81;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_81) : "r"(even_80), "r"(lo_84));
                        uint32_t odd_81;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_81) : "r"(odd_80), "r"(hi_84));
                        uint32_t _add_f32x2_to_f16x2_468;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_468) : "f"(sv[84]), "f"(sv[85]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_85;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_85) : "r"(_add_f32x2_to_f16x2_468));
                        uint32_t _add_f32x2_to_f16x2_469;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_469) : "f"(sv[86]), "f"(sv[87]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_85;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_85) : "r"(_add_f32x2_to_f16x2_469));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_471;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_471) : "r"(lo_85));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_472;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_472) : "r"(hi_85));
                        uint32_t _mov_b32_pack_u16x2_470;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_470) : "h"(_cvt_satfinite_e4m3x2_f16x2_471), "h"(_cvt_satfinite_e4m3x2_f16x2_472));
                        pw_2[21] = _mov_b32_pack_u16x2_470;
                        uint32_t even_82;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_82) : "r"(even_81), "r"(lo_85));
                        uint32_t odd_82;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_82) : "r"(odd_81), "r"(hi_85));
                        uint32_t _add_f32x2_to_f16x2_473;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_473) : "f"(sv[88]), "f"(sv[89]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_86;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_86) : "r"(_add_f32x2_to_f16x2_473));
                        uint32_t _add_f32x2_to_f16x2_474;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_474) : "f"(sv[90]), "f"(sv[91]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_86;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_86) : "r"(_add_f32x2_to_f16x2_474));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_476;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_476) : "r"(lo_86));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_477;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_477) : "r"(hi_86));
                        uint32_t _mov_b32_pack_u16x2_475;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_475) : "h"(_cvt_satfinite_e4m3x2_f16x2_476), "h"(_cvt_satfinite_e4m3x2_f16x2_477));
                        pw_2[22] = _mov_b32_pack_u16x2_475;
                        uint32_t even_83;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_83) : "r"(even_82), "r"(lo_86));
                        uint32_t odd_83;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_83) : "r"(odd_82), "r"(hi_86));
                        uint32_t _add_f32x2_to_f16x2_478;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_478) : "f"(sv[92]), "f"(sv[93]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_87;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_87) : "r"(_add_f32x2_to_f16x2_478));
                        uint32_t _add_f32x2_to_f16x2_479;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_479) : "f"(sv[94]), "f"(sv[95]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_87;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_87) : "r"(_add_f32x2_to_f16x2_479));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_481;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_481) : "r"(lo_87));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_482;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_482) : "r"(hi_87));
                        uint32_t _mov_b32_pack_u16x2_480;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_480) : "h"(_cvt_satfinite_e4m3x2_f16x2_481), "h"(_cvt_satfinite_e4m3x2_f16x2_482));
                        pw_2[23] = _mov_b32_pack_u16x2_480;
                        uint32_t even_84;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_84) : "r"(even_83), "r"(lo_87));
                        uint32_t odd_84;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_84) : "r"(odd_83), "r"(hi_87));
                        uint32_t _add_f32x2_to_f16x2_483;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_483) : "f"(sv[96]), "f"(sv[97]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_88;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_88) : "r"(_add_f32x2_to_f16x2_483));
                        uint32_t _add_f32x2_to_f16x2_484;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_484) : "f"(sv[98]), "f"(sv[99]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_88;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_88) : "r"(_add_f32x2_to_f16x2_484));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_486;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_486) : "r"(lo_88));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_487;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_487) : "r"(hi_88));
                        uint32_t _mov_b32_pack_u16x2_485;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_485) : "h"(_cvt_satfinite_e4m3x2_f16x2_486), "h"(_cvt_satfinite_e4m3x2_f16x2_487));
                        pw_2[24] = _mov_b32_pack_u16x2_485;
                        uint32_t even_85;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_85) : "r"(even_84), "r"(lo_88));
                        uint32_t odd_85;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_85) : "r"(odd_84), "r"(hi_88));
                        uint32_t _add_f32x2_to_f16x2_488;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_488) : "f"(sv[100]), "f"(sv[101]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_89;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_89) : "r"(_add_f32x2_to_f16x2_488));
                        uint32_t _add_f32x2_to_f16x2_489;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_489) : "f"(sv[102]), "f"(sv[103]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_89;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_89) : "r"(_add_f32x2_to_f16x2_489));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_491;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_491) : "r"(lo_89));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_492;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_492) : "r"(hi_89));
                        uint32_t _mov_b32_pack_u16x2_490;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_490) : "h"(_cvt_satfinite_e4m3x2_f16x2_491), "h"(_cvt_satfinite_e4m3x2_f16x2_492));
                        pw_2[25] = _mov_b32_pack_u16x2_490;
                        uint32_t even_86;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_86) : "r"(even_85), "r"(lo_89));
                        uint32_t odd_86;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_86) : "r"(odd_85), "r"(hi_89));
                        uint32_t _add_f32x2_to_f16x2_493;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_493) : "f"(sv[104]), "f"(sv[105]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_90;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_90) : "r"(_add_f32x2_to_f16x2_493));
                        uint32_t _add_f32x2_to_f16x2_494;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_494) : "f"(sv[106]), "f"(sv[107]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_90;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_90) : "r"(_add_f32x2_to_f16x2_494));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_496;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_496) : "r"(lo_90));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_497;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_497) : "r"(hi_90));
                        uint32_t _mov_b32_pack_u16x2_495;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_495) : "h"(_cvt_satfinite_e4m3x2_f16x2_496), "h"(_cvt_satfinite_e4m3x2_f16x2_497));
                        pw_2[26] = _mov_b32_pack_u16x2_495;
                        uint32_t even_87;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_87) : "r"(even_86), "r"(lo_90));
                        uint32_t odd_87;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_87) : "r"(odd_86), "r"(hi_90));
                        uint32_t _add_f32x2_to_f16x2_498;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_498) : "f"(sv[108]), "f"(sv[109]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_91;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_91) : "r"(_add_f32x2_to_f16x2_498));
                        uint32_t _add_f32x2_to_f16x2_499;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_499) : "f"(sv[110]), "f"(sv[111]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_91;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_91) : "r"(_add_f32x2_to_f16x2_499));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_501;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_501) : "r"(lo_91));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_502;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_502) : "r"(hi_91));
                        uint32_t _mov_b32_pack_u16x2_500;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_500) : "h"(_cvt_satfinite_e4m3x2_f16x2_501), "h"(_cvt_satfinite_e4m3x2_f16x2_502));
                        pw_2[27] = _mov_b32_pack_u16x2_500;
                        uint32_t even_88;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_88) : "r"(even_87), "r"(lo_91));
                        uint32_t odd_88;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_88) : "r"(odd_87), "r"(hi_91));
                        uint32_t _add_f32x2_to_f16x2_503;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_503) : "f"(sv[112]), "f"(sv[113]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_92;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_92) : "r"(_add_f32x2_to_f16x2_503));
                        uint32_t _add_f32x2_to_f16x2_504;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_504) : "f"(sv[114]), "f"(sv[115]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_92;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_92) : "r"(_add_f32x2_to_f16x2_504));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_506;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_506) : "r"(lo_92));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_507;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_507) : "r"(hi_92));
                        uint32_t _mov_b32_pack_u16x2_505;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_505) : "h"(_cvt_satfinite_e4m3x2_f16x2_506), "h"(_cvt_satfinite_e4m3x2_f16x2_507));
                        pw_2[28] = _mov_b32_pack_u16x2_505;
                        uint32_t even_89;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_89) : "r"(even_88), "r"(lo_92));
                        uint32_t odd_89;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_89) : "r"(odd_88), "r"(hi_92));
                        uint32_t _add_f32x2_to_f16x2_508;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_508) : "f"(sv[116]), "f"(sv[117]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_93;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_93) : "r"(_add_f32x2_to_f16x2_508));
                        uint32_t _add_f32x2_to_f16x2_509;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_509) : "f"(sv[118]), "f"(sv[119]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_93;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_93) : "r"(_add_f32x2_to_f16x2_509));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_511;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_511) : "r"(lo_93));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_512;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_512) : "r"(hi_93));
                        uint32_t _mov_b32_pack_u16x2_510;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_510) : "h"(_cvt_satfinite_e4m3x2_f16x2_511), "h"(_cvt_satfinite_e4m3x2_f16x2_512));
                        pw_2[29] = _mov_b32_pack_u16x2_510;
                        uint32_t even_90;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_90) : "r"(even_89), "r"(lo_93));
                        uint32_t odd_90;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_90) : "r"(odd_89), "r"(hi_93));
                        uint32_t _add_f32x2_to_f16x2_513;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_513) : "f"(sv[120]), "f"(sv[121]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_94;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_94) : "r"(_add_f32x2_to_f16x2_513));
                        uint32_t _add_f32x2_to_f16x2_514;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_514) : "f"(sv[122]), "f"(sv[123]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_94;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_94) : "r"(_add_f32x2_to_f16x2_514));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_516;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_516) : "r"(lo_94));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_517;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_517) : "r"(hi_94));
                        uint32_t _mov_b32_pack_u16x2_515;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_515) : "h"(_cvt_satfinite_e4m3x2_f16x2_516), "h"(_cvt_satfinite_e4m3x2_f16x2_517));
                        pw_2[30] = _mov_b32_pack_u16x2_515;
                        uint32_t even_91;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_91) : "r"(even_90), "r"(lo_94));
                        uint32_t odd_91;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_91) : "r"(odd_90), "r"(hi_94));
                        uint32_t _add_f32x2_to_f16x2_518;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_518) : "f"(sv[124]), "f"(sv[125]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t lo_95;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(lo_95) : "r"(_add_f32x2_to_f16x2_518));
                        uint32_t _add_f32x2_to_f16x2_519;
                        asm("{\n\t.reg .b64 pa, pb;\n\tmov.b64 pa, {%1, %2};\n\tmov.b64 pb, {%3, %4};\n\tadd.rz.ftz.f16x2.f32x2.f32x2 %0, pa, pb;\n\t}" : "=r"(_add_f32x2_to_f16x2_519) : "f"(sv[126]), "f"(sv[127]), "f"(neg_scaled_max_2), "f"(neg_scaled_max_2));
                        uint32_t hi_95;
                        asm("ex2.approx.f16x2 %0, %1;" : "=r"(hi_95) : "r"(_add_f32x2_to_f16x2_519));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_521;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_521) : "r"(lo_95));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_522;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_522) : "r"(hi_95));
                        uint32_t _mov_b32_pack_u16x2_520;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_520) : "h"(_cvt_satfinite_e4m3x2_f16x2_521), "h"(_cvt_satfinite_e4m3x2_f16x2_522));
                        pw_2[31] = _mov_b32_pack_u16x2_520;
                        uint32_t even_92;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(even_92) : "r"(even_91), "r"(lo_95));
                        uint32_t odd_92;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(odd_92) : "r"(odd_91), "r"(hi_95));
                        uint32_t both_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(both_2) : "r"(even_92), "r"(odd_92));
                        float _cvt_f32_f16_523;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_523) : "h"((uint16_t)(both_2 & 65535)));
                        float _cvt_f32_f16_524;
                        asm("cvt.f32.f16 %0, %1;" : "=f"(_cvt_f32_f16_524) : "h"((uint16_t)(both_2 >> 16)));
                        float block_sum_2 = _cvt_f32_f16_523 + _cvt_f32_f16_524;
                        row_sum_val = __fmaf_rn(row_sum_val, acc_scale_2, block_sum_2);
                        if (n_iter_2 + 1 < num_blocks) {
                            mbarrier_wait(s_full_addr + (half) * 8, _phase_s_full);
                            _phase_s_full ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                            #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                            #endif
                            asm volatile(
                                "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(red0)
                                : "r"(s_base));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                        }
                        mbarrier_wait(corr_done_addr + (half) * 8, _phase_corr_done);
                        _phase_corr_done ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        tmem_st_x32(s_base, pw_2);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        blk += 1;
                        row_max_val = row_max_val;
                        row_sum_val = row_sum_val;
                    }
                    int _parity_pv_done = (int)((unsigned int)blk % 2) ^ 1;
                    mbarrier_wait(pv_done_addr, _parity_pv_done);
                    int _parity_pv_done_1 = (int)((unsigned int)blk % 2) ^ 1;
                    mbarrier_wait(pv_done_addr + 8, _parity_pv_done_1);
                    sScale[half * 128 + row] = row_max_val;
                    sSum[half * 128 + row] = row_sum_val;
                    asm volatile("barrier.sync 2, 256;" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float a0 = sScale[row];
                    float a1 = sScale[128 + row];
                    float l0 = sSum[row];
                    float l1 = sSum[128 + row];
                    float m = fmaxf(a0, a1);
                    float f0 = 0.0f;
                    float f1 = 0.0f;
                    if (a0 > -CUDART_INF_F) {
                        float _exp2_525 = approx_exp2((a0 - m) * scale_log2);
                        f0 = _exp2_525;
                    }
                    if (a1 > -CUDART_INF_F) {
                        float _exp2_526 = approx_exp2((a1 - m) * scale_log2);
                        f1 = _exp2_526;
                    }
                    float total = f0 * l0 + f1 * l1;
                    float final_scale = 0.0f;
                    if (total != 0.0f && total == total) {
                        float _rcp_527 = approx_rcp(total);
                        final_scale = _rcp_527 * *v_global_scale_ptr;
                    }
                    float g0 = f0 * final_scale;
                    float g1 = f1 * final_scale;
                    int o_base0 = taddr + (unsigned int)(256 + half * 64) + lane_off;
                    int cta_tok0 = q0 + cta_rank * 32;
                    if (cta_tok0 + 32 <= seq_len_q) {
                        int slab_addr = smem_o_addr + (unsigned int)((obuf * 2 + half) * 16384);
                        if (warp == 0) {
                            if (elect_sync()) {
                                asm volatile("cp.async.bulk.wait_group.read 1;");
                            }
                        }
                        asm volatile("barrier.sync 2, 256;" ::: "memory");
                        #pragma unroll
                        for (int col = 0; col < 4; col++) {
                            float o0[16];
                            float o1[16];
                            tmem_ld_x16(&o0[0], o_base0 + col * 16);
                            tmem_ld_x16(&o1[0], o_base0 + (128 + col * 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            const float2 _scale2_528 = {g1, g1};
                            #pragma unroll
                            for (int _ls = 0; _ls < 8; _ls++)
                                mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o1)[_ls], _scale2_528);
                            o0[0] = __fmaf_rn(o0[0], g0, o1[0]);
                            o0[1] = __fmaf_rn(o0[1], g0, o1[1]);
                            o0[2] = __fmaf_rn(o0[2], g0, o1[2]);
                            o0[3] = __fmaf_rn(o0[3], g0, o1[3]);
                            o0[4] = __fmaf_rn(o0[4], g0, o1[4]);
                            o0[5] = __fmaf_rn(o0[5], g0, o1[5]);
                            o0[6] = __fmaf_rn(o0[6], g0, o1[6]);
                            o0[7] = __fmaf_rn(o0[7], g0, o1[7]);
                            o0[8] = __fmaf_rn(o0[8], g0, o1[8]);
                            o0[9] = __fmaf_rn(o0[9], g0, o1[9]);
                            o0[10] = __fmaf_rn(o0[10], g0, o1[10]);
                            o0[11] = __fmaf_rn(o0[11], g0, o1[11]);
                            o0[12] = __fmaf_rn(o0[12], g0, o1[12]);
                            o0[13] = __fmaf_rn(o0[13], g0, o1[13]);
                            o0[14] = __fmaf_rn(o0[14], g0, o1[14]);
                            o0[15] = __fmaf_rn(o0[15], g0, o1[15]);
                            unsigned int packed[8];
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 0], o0[_lp*2+1 + 0]));
                                packed[_lp] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 2], o0[_lp*2+1 + 2]));
                                packed[_lp + 1] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 4], o0[_lp*2+1 + 4]));
                                packed[_lp + 2] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 6], o0[_lp*2+1 + 6]));
                                packed[_lp + 3] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 8], o0[_lp*2+1 + 8]));
                                packed[_lp + 4] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 10], o0[_lp*2+1 + 10]));
                                packed[_lp + 5] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 12], o0[_lp*2+1 + 12]));
                                packed[_lp + 6] = *(uint32_t*)&_h2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __half2 _h2 = __float22half2_rn(make_float2(o0[_lp*2 + 14], o0[_lp*2+1 + 14]));
                                packed[_lp + 7] = *(uint32_t*)&_h2;
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((slab_addr + (row * 128 + col * 32 ^ (row * 128 + col * 32 >> 7 & 7) << 4))), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((slab_addr + (row * 128 + (col * 32 + 16) ^ (row * 128 + (col * 32 + 16) >> 7 & 7) << 4))), "r"(packed[4]), "r"(packed[5]), "r"(packed[6]), "r"(packed[7]) : "memory");
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                tma_store_3d((&O), 0, head_q0, seq_off_q + cta_tok0, smem_o_addr + (unsigned int)(obuf * 2 * 16384));
                                tma_store_3d((&O), 64, head_q0, seq_off_q + cta_tok0, smem_o_addr + (unsigned int)((obuf * 2 + 1) * 16384));
                                asm volatile("cp.async.bulk.commit_group;");
                            }
                        }
                        obuf = 1 - obuf;
                    } else {
                        int head = row % HG;
                        long long out_row = (long long)(seq_off_q + tok) * (long long)num_heads_q + (long long)(head_q0 + head);
                        #pragma unroll
                        for (int col_1 = 0; col_1 < 4; col_1++) {
                            float o0_1[16];
                            float o1_1[16];
                            tmem_ld_x16(&o0_1[0], o_base0 + col_1 * 16);
                            tmem_ld_x16(&o1_1[0], o_base0 + (128 + col_1 * 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            if (tok < seq_len_q) {
                                const float2 _scale2_529 = {g1, g1};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o1_1)[_ls], _scale2_529);
                                o0_1[0] = __fmaf_rn(o0_1[0], g0, o1_1[0]);
                                o0_1[1] = __fmaf_rn(o0_1[1], g0, o1_1[1]);
                                o0_1[2] = __fmaf_rn(o0_1[2], g0, o1_1[2]);
                                o0_1[3] = __fmaf_rn(o0_1[3], g0, o1_1[3]);
                                o0_1[4] = __fmaf_rn(o0_1[4], g0, o1_1[4]);
                                o0_1[5] = __fmaf_rn(o0_1[5], g0, o1_1[5]);
                                o0_1[6] = __fmaf_rn(o0_1[6], g0, o1_1[6]);
                                o0_1[7] = __fmaf_rn(o0_1[7], g0, o1_1[7]);
                                o0_1[8] = __fmaf_rn(o0_1[8], g0, o1_1[8]);
                                o0_1[9] = __fmaf_rn(o0_1[9], g0, o1_1[9]);
                                o0_1[10] = __fmaf_rn(o0_1[10], g0, o1_1[10]);
                                o0_1[11] = __fmaf_rn(o0_1[11], g0, o1_1[11]);
                                o0_1[12] = __fmaf_rn(o0_1[12], g0, o1_1[12]);
                                o0_1[13] = __fmaf_rn(o0_1[13], g0, o1_1[13]);
                                o0_1[14] = __fmaf_rn(o0_1[14], g0, o1_1[14]);
                                o0_1[15] = __fmaf_rn(o0_1[15], g0, o1_1[15]);
                                unsigned int packed_1[8];
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 0], o0_1[_lp*2+1 + 0]));
                                    packed_1[_lp] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 2], o0_1[_lp*2+1 + 2]));
                                    packed_1[_lp + 1] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 4], o0_1[_lp*2+1 + 4]));
                                    packed_1[_lp + 2] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 6], o0_1[_lp*2+1 + 6]));
                                    packed_1[_lp + 3] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 8], o0_1[_lp*2+1 + 8]));
                                    packed_1[_lp + 4] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 10], o0_1[_lp*2+1 + 10]));
                                    packed_1[_lp + 5] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 12], o0_1[_lp*2+1 + 12]));
                                    packed_1[_lp + 6] = *(uint32_t*)&_h2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __half2 _h2 = __float22half2_rn(make_float2(o0_1[_lp*2 + 14], o0_1[_lp*2+1 + 14]));
                                    packed_1[_lp + 7] = *(uint32_t*)&_h2;
                                }
                                long long o_elem = out_row * 128ll + (long long)(half * 64 + col_1 * 16);
                                reinterpret_cast<int4*>(O_ptr + o_elem)[0] = reinterpret_cast<int4*>(packed_1)[0];
                                reinterpret_cast<int4*>(O_ptr + (o_elem + 8ll))[0] = reinterpret_cast<int4*>(packed_1 + (4))[0];
                            }
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 2, 256;" ::: "memory");
                }
                mbarrier_wait(work_full_addr + (work_stage) * 8, _phase_work_full);
                uint32_t clc_valid = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(clc_valid)
                    : "r"(work_response_addr + work_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_x = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_x)
                    : "r"(work_response_addr + work_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_y = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_y)
                    : "r"(work_response_addr + work_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_z = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_z)
                    : "r"(work_response_addr + work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (work_stage) * 8), "r"(0) : "memory");
                work_stage += 1;
                if (work_stage == 2) { work_stage = 0; _phase_work_full ^= 1; }
                if (clc_valid == 0) {
                    break;
                }
                bx = clc_x;
                by = clc_y;
                bz = clc_z;
            }
            if (warp == 0) {
                if (elect_sync()) {
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                }
            }
        }
    }
    // ---- Role: correction ----
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
        { // correction_main
            int row_1 = warp % 4 * 32 + lane;
            unsigned int lane_off_1 = (unsigned int)(warp % 4 * 32 << 16);
            int blk_1 = 0;
            unsigned int work_stage_1 = 0;
            int bx_1 = blockIdx.x;
            int by_1 = blockIdx.y;
            int bz_1 = blockIdx.z;
            unsigned int _phase_corr_sig_0 = 0;
            unsigned int _phase_pv_done_0 = 0;
            unsigned int _phase_corr_sig_1 = 0;
            unsigned int _phase_pv_done_1 = 0;
            unsigned int _phase_work_full_1 = 0;
            #pragma unroll 1
            while (true) {
                int tile_m_1 = bx_1 / 2;
                int hg_tile_1 = tile_m_1 % (heads_per_group / HG);
                int qo_tile_1 = tile_m_1 / (heads_per_group / HG);
                int head_kv_1 = by_1;
                int batch_1 = bz_1;
                int seq_off_q_1 = cu_seq_lens_q[batch_1];
                int seq_len_q_1 = cu_seq_lens_q[batch_1 + 1] - seq_off_q_1;
                int seq_len_kv_1 = seq_lens_kv_ptr[batch_1];
                int q0_1 = qo_tile_1 * 64;
                int visible_1 = seq_len_kv_1;
                int first_visible_1 = seq_len_kv_1;
                int num_blocks_1 = (visible_1 + 256 - 1) / 256;
                if (q0_1 >= seq_len_q_1 || visible_1 <= 0) {
                    num_blocks_1 = 0;
                }
                int n_full_1 = first_visible_1 / 256;
                if (n_full_1 < 0) {
                    n_full_1 = 0;
                }
                int blk0_1 = 0;
                int n_lead_1 = 0;
                if (num_blocks_1 > 0) {
                    int last_q1_1 = q0_1 + 64;
                    if (last_q1_1 > seq_len_q_1) {
                        last_q1_1 = seq_len_q_1;
                    }
                    int lo_first_1 = vw_starts[seq_off_q_1 + q0_1];
                    int lo_last_1 = vw_starts[seq_off_q_1 + last_q1_1 - 1];
                    int hi_first_1 = vw_ends[seq_off_q_1 + q0_1] + 1;
                    int hi_last_1 = vw_ends[seq_off_q_1 + last_q1_1 - 1] + 1;
                    if (hi_first_1 > seq_len_kv_1) {
                        hi_first_1 = seq_len_kv_1;
                    }
                    if (hi_last_1 > seq_len_kv_1) {
                        hi_last_1 = seq_len_kv_1;
                    }
                    blk0_1 = lo_first_1 / 256;
                    num_blocks_1 = (hi_last_1 + 256 - 1) / 256 - blk0_1;
                    if (num_blocks_1 < 0) {
                        num_blocks_1 = 0;
                    }
                    n_lead_1 = (lo_last_1 + 256 - 1) / 256 - blk0_1;
                    n_full_1 = hi_first_1 / 256 - blk0_1;
                    if (n_lead_1 > num_blocks_1) {
                        n_lead_1 = num_blocks_1;
                    }
                    if (n_full_1 > num_blocks_1) {
                        n_full_1 = num_blocks_1;
                    }
                    if (n_full_1 < n_lead_1) {
                        n_full_1 = n_lead_1;
                    }
                }
                int head_q0_1 = head_kv_1 * heads_per_group + hg_tile_1 * HG;
                if (num_blocks_1 > 0) {
                    #pragma unroll 1
                    for (int n_iter_3 = 0; n_iter_3 < num_blocks_1; n_iter_3++) {
                        mbarrier_wait_hint(corr_sig_addr, _phase_corr_sig_0, 1000000);
                        _phase_corr_sig_0 ^= 1;
                        float scale = sScale[row_1];
                        if (n_iter_3 > 0) {
                            mbarrier_wait_hint(pv_done_addr, _phase_pv_done_0, 1000000);
                            _phase_pv_done_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _warp_vote_0 = __any_sync(0xFFFFFFFF, scale < 1.0f);
                            if (_warp_vote_0 != 0) {
                                #pragma unroll
                                for (int cr_col = 0; cr_col < HEAD_DIM / 16; cr_col++) {
                                    int cr_addr = taddr + 256 + lane_off_1 + (unsigned int)(cr_col * 16);
                                    float acc[16];
                                    tmem_ld_x16(&acc[0], cr_addr);
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    const float2 _scale2_1 = {scale, scale};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 8; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(acc)[_ls], _scale2_1);
                                    tmem_st_x16_f32(cr_addr, acc);
                                }
                                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            }
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(corr_done_addr);
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr) & 0xFEFFFFFF) : "memory");
                        mbarrier_wait_hint(corr_sig_addr + 8, _phase_corr_sig_1, 1000000);
                        _phase_corr_sig_1 ^= 1;
                        float scale_0 = sScale[128 + row_1];
                        if (n_iter_3 > 0) {
                            mbarrier_wait_hint(pv_done_addr + 8, _phase_pv_done_1, 1000000);
                            _phase_pv_done_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _warp_vote_2 = __any_sync(0xFFFFFFFF, scale_0 < 1.0f);
                            if (_warp_vote_2 != 0) {
                                #pragma unroll
                                for (int cr_col_1 = 0; cr_col_1 < HEAD_DIM / 16; cr_col_1++) {
                                    int cr_addr_1 = taddr + 384 + lane_off_1 + (unsigned int)(cr_col_1 * 16);
                                    float acc_1[16];
                                    tmem_ld_x16(&acc_1[0], cr_addr_1);
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    const float2 _scale2_3 = {scale_0, scale_0};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 8; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(acc_1)[_ls], _scale2_3);
                                    tmem_st_x16_f32(cr_addr_1, acc_1);
                                }
                                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            }
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(corr_done_addr + 8);
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + 8) & 0xFEFFFFFF) : "memory");
                        blk_1 += 1;
                    }
                    mbarrier_wait_hint(pv_done_addr, _phase_pv_done_0, 1000000);
                    _phase_pv_done_0 ^= 1;
                    mbarrier_wait_hint(pv_done_addr + 8, _phase_pv_done_1, 1000000);
                    _phase_pv_done_1 ^= 1;
                }
                mbarrier_wait(work_full_addr + (work_stage_1) * 8, _phase_work_full_1);
                uint32_t clc_valid_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(clc_valid_1)
                    : "r"(work_response_addr + work_stage_1 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_x_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_x_1)
                    : "r"(work_response_addr + work_stage_1 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_y_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_y_1)
                    : "r"(work_response_addr + work_stage_1 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_z_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_z_1)
                    : "r"(work_response_addr + work_stage_1 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (work_stage_1) * 8), "r"(0) : "memory");
                work_stage_1 += 1;
                if (work_stage_1 == 2) { work_stage_1 = 0; _phase_work_full_1 ^= 1; }
                if (clc_valid_1 == 0) {
                    break;
                }
                bx_1 = clc_x_1;
                by_1 = clc_y_1;
                bz_1 = clc_z_1;
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 12) {
        { // mma_main
            unsigned int work_stage_2 = 0;
            unsigned int _phase_q_full = 0;
            unsigned int _phase_kv_full = 0;
            unsigned int _phase_s_empty_0 = 1;
            unsigned int _phase_p_full_0 = 0;
            unsigned int _phase_work_full_2 = 0;
            if (cta_rank == 0) {
                unsigned int q_stage = 0;
                unsigned int k_stage = 0;
                int bx_2 = blockIdx.x;
                int by_2 = blockIdx.y;
                int bz_2 = blockIdx.z;
                int qk_gen = 0;
                int pv_gen = 0;
                #pragma unroll 1
                while (true) {
                    int tile_m_2 = bx_2 / 2;
                    int hg_tile_2 = tile_m_2 % (heads_per_group / HG);
                    int qo_tile_2 = tile_m_2 / (heads_per_group / HG);
                    int head_kv_2 = by_2;
                    int batch_2 = bz_2;
                    int seq_off_q_2 = cu_seq_lens_q[batch_2];
                    int seq_len_q_2 = cu_seq_lens_q[batch_2 + 1] - seq_off_q_2;
                    int seq_len_kv_2 = seq_lens_kv_ptr[batch_2];
                    int q0_2 = qo_tile_2 * 64;
                    int visible_2 = seq_len_kv_2;
                    int first_visible_2 = seq_len_kv_2;
                    int num_blocks_2 = (visible_2 + 256 - 1) / 256;
                    if (q0_2 >= seq_len_q_2 || visible_2 <= 0) {
                        num_blocks_2 = 0;
                    }
                    int n_full_2 = first_visible_2 / 256;
                    if (n_full_2 < 0) {
                        n_full_2 = 0;
                    }
                    int blk0_2 = 0;
                    int n_lead_2 = 0;
                    if (num_blocks_2 > 0) {
                        int last_q1_2 = q0_2 + 64;
                        if (last_q1_2 > seq_len_q_2) {
                            last_q1_2 = seq_len_q_2;
                        }
                        int lo_first_2 = vw_starts[seq_off_q_2 + q0_2];
                        int lo_last_2 = vw_starts[seq_off_q_2 + last_q1_2 - 1];
                        int hi_first_2 = vw_ends[seq_off_q_2 + q0_2] + 1;
                        int hi_last_2 = vw_ends[seq_off_q_2 + last_q1_2 - 1] + 1;
                        if (hi_first_2 > seq_len_kv_2) {
                            hi_first_2 = seq_len_kv_2;
                        }
                        if (hi_last_2 > seq_len_kv_2) {
                            hi_last_2 = seq_len_kv_2;
                        }
                        blk0_2 = lo_first_2 / 256;
                        num_blocks_2 = (hi_last_2 + 256 - 1) / 256 - blk0_2;
                        if (num_blocks_2 < 0) {
                            num_blocks_2 = 0;
                        }
                        n_lead_2 = (lo_last_2 + 256 - 1) / 256 - blk0_2;
                        n_full_2 = hi_first_2 / 256 - blk0_2;
                        if (n_lead_2 > num_blocks_2) {
                            n_lead_2 = num_blocks_2;
                        }
                        if (n_full_2 > num_blocks_2) {
                            n_full_2 = num_blocks_2;
                        }
                        if (n_full_2 < n_lead_2) {
                            n_full_2 = n_lead_2;
                        }
                    }
                    int head_q0_2 = head_kv_2 * heads_per_group + hg_tile_2 * HG;
                    if (num_blocks_2 > 0) {
                        mbarrier_wait_cluster_hint(q_full_addr + (q_stage) * 8, _phase_q_full, 10000000);
                        int lead_n = ((num_blocks_2 > 1) ? 2 : 1);
                        #pragma unroll 1
                        for (int lead_iter = 0; lead_iter < lead_n; lead_iter++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_hint(s_empty_addr, _phase_s_empty_0, 1000000);
                            _phase_s_empty_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo = make_warp_uniform((((smem_q_addr) >> 4) & 0x7FFF) + (q_stage) * 1024);
                            int b_lo = make_warp_uniform((((smem_k_addr) >> 4) & 0x7FFF) + (k_stage * 4) * 512);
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
                    "mov.b32 id, 807403536;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 4;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo), "r"(b_lo), "r"(tmem_scores_0), "r"(0) : "memory");
                            elect_commit_cg2_multicast(s_full_addr, (uint16_t)(3));
                            qk_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 4) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                        #pragma unroll 1
                        for (int n_iter_4 = 0; n_iter_4 < num_blocks_2 - 2; n_iter_4++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_hint(p_full_addr, _phase_p_full_0, 1000000);
                            _phase_p_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_1 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x2000000) + (k_stage * 4 + 2) * 512;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0x80004020;\n\t"
                    "mov.b32 id, 807469072;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(b_lo_1), "r"(tmem_probs_0), "r"(((n_iter_4 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr, (uint16_t)(3));
                            mbarrier_wait_hint(s_empty_addr, _phase_s_empty_0, 1000000);
                            _phase_s_empty_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_1 = make_warp_uniform((((smem_q_addr) >> 4) & 0x7FFF) + (q_stage) * 1024);
                            int b_lo_0 = make_warp_uniform((((smem_k_addr) >> 4) & 0x7FFF) + (k_stage * 4) * 512);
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
                    "mov.b32 id, 807403536;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 4;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_1), "r"(b_lo_0), "r"(tmem_scores_0), "r"(0) : "memory");
                            elect_commit_cg2_multicast(s_full_addr, (uint16_t)(3));
                            qk_gen += 1;
                            pv_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 4) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                        elect_commit_cg2_multicast(q_empty_addr + (q_stage) * 8, (uint16_t)(3));
                        q_stage += 1;
                        if (q_stage == 2) { q_stage = 0; _phase_q_full ^= 1; }
                        #pragma unroll 1
                        for (int tail_iter = 0; tail_iter < lead_n; tail_iter++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_hint(p_full_addr, _phase_p_full_0, 1000000);
                            _phase_p_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_2 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x2000000) + (k_stage * 4 + 2) * 512;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0x80004020;\n\t"
                    "mov.b32 id, 807469072;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(b_lo_2), "r"(tmem_probs_0), "r"(((((num_blocks_2 - lead_n + tail_iter == 0) ? 1 : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr, (uint16_t)(3));
                            pv_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 4) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                    }
                    mbarrier_wait(work_full_addr + (work_stage_2) * 8, _phase_work_full_2);
                    uint32_t clc_valid_2 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(clc_valid_2)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_x_2 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_x_2)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_y_2 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_y_2)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_z_2 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_z_2)
                        : "r"(work_response_addr + work_stage_2 * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_2) * 8), "r"(0) : "memory");
                    work_stage_2 += 1;
                    if (work_stage_2 == 2) { work_stage_2 = 0; _phase_work_full_2 ^= 1; }
                    if (clc_valid_2 == 0) {
                        break;
                    }
                    bx_2 = clc_x_2;
                    by_2 = clc_y_2;
                    bz_2 = clc_z_2;
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp == 13) {
        { // load_main
            unsigned int q_stage_1 = 0;
            unsigned int raw_stage = 0;
            int pg = 0;
            unsigned int work_stage_3 = 0;
            int bx_3 = blockIdx.x;
            int by_3 = blockIdx.y;
            int bz_3 = blockIdx.z;
            int sc_page = ((num_heads_kv == 1) ? 512 : 1024);
            sc_page = 512;
            unsigned int _phase_q_empty = 1;
            unsigned int _phase_raw_empty = 1;
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_work_full_3 = 0;
            #pragma unroll 1
            while (true) {
                int tile_m_3 = bx_3 / 2;
                int hg_tile_3 = tile_m_3 % (heads_per_group / HG);
                int qo_tile_3 = tile_m_3 / (heads_per_group / HG);
                int head_kv_3 = by_3;
                int batch_3 = bz_3;
                int seq_off_q_3 = cu_seq_lens_q[batch_3];
                int seq_len_q_3 = cu_seq_lens_q[batch_3 + 1] - seq_off_q_3;
                int seq_len_kv_3 = seq_lens_kv_ptr[batch_3];
                int q0_3 = qo_tile_3 * 64;
                int visible_3 = seq_len_kv_3;
                int first_visible_3 = seq_len_kv_3;
                int num_blocks_3 = (visible_3 + 256 - 1) / 256;
                if (q0_3 >= seq_len_q_3 || visible_3 <= 0) {
                    num_blocks_3 = 0;
                }
                int n_full_3 = first_visible_3 / 256;
                if (n_full_3 < 0) {
                    n_full_3 = 0;
                }
                int blk0_3 = 0;
                int n_lead_3 = 0;
                if (num_blocks_3 > 0) {
                    int last_q1_3 = q0_3 + 64;
                    if (last_q1_3 > seq_len_q_3) {
                        last_q1_3 = seq_len_q_3;
                    }
                    int lo_first_3 = vw_starts[seq_off_q_3 + q0_3];
                    int lo_last_3 = vw_starts[seq_off_q_3 + last_q1_3 - 1];
                    int hi_first_3 = vw_ends[seq_off_q_3 + q0_3] + 1;
                    int hi_last_3 = vw_ends[seq_off_q_3 + last_q1_3 - 1] + 1;
                    if (hi_first_3 > seq_len_kv_3) {
                        hi_first_3 = seq_len_kv_3;
                    }
                    if (hi_last_3 > seq_len_kv_3) {
                        hi_last_3 = seq_len_kv_3;
                    }
                    blk0_3 = lo_first_3 / 256;
                    num_blocks_3 = (hi_last_3 + 256 - 1) / 256 - blk0_3;
                    if (num_blocks_3 < 0) {
                        num_blocks_3 = 0;
                    }
                    n_lead_3 = (lo_last_3 + 256 - 1) / 256 - blk0_3;
                    n_full_3 = hi_first_3 / 256 - blk0_3;
                    if (n_lead_3 > num_blocks_3) {
                        n_lead_3 = num_blocks_3;
                    }
                    if (n_full_3 > num_blocks_3) {
                        n_full_3 = num_blocks_3;
                    }
                    if (n_full_3 < n_lead_3) {
                        n_full_3 = n_lead_3;
                    }
                }
                int head_q0_3 = head_kv_3 * heads_per_group + hg_tile_3 * HG;
                if (num_blocks_3 > 0) {
                    #pragma unroll 1
                    for (int pf_blk = 0; pf_blk < 6; pf_blk++) {
                        __syncwarp();
                        if (lane < 4 && pf_blk < num_blocks_3) {
                            int flat = 4 * (blk0_3 + pf_blk) + lane;
                            if (flat > max_pages_per_seq - 1) {
                                flat = max_pages_per_seq - 1;
                            }
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                                :: "r"(page_ids_addr + (unsigned int)((pg + pf_blk) % 8 * 16 + lane * 4)), "l"(page_table_ptr + (batch_3 * max_pages_per_seq + flat)));
                        }
                        asm volatile("cp.async.commit_group;");
                    }
                    mbarrier_wait(q_empty_addr + (q_stage_1) * 8, _phase_q_empty);
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        tma_3d_gmem2smem_cta2(smem_q_addr + q_stage_1 * 16384, (&Q), 0, head_q0_3, seq_off_q_3 + q0_3 + cta_rank * 32, ((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF));
                    }
                    q_stage_1 += 1;
                    if (q_stage_1 == 2) { q_stage_1 = 0; _phase_q_empty ^= 1; }
                    int lag = ((num_blocks_3 > 1) ? 2 : 1);
                    #pragma unroll 1
                    for (int s = 0; s < num_blocks_3 + lag; s++) {
                        int kpg[4] = {0};
                        int vpg[4] = {0};
                        if (s < num_blocks_3) {
                            asm volatile("cp.async.wait_group 5;");
                            __syncwarp();
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&kpg[0])), "=r"(*reinterpret_cast<uint32_t*>(&kpg[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&kpg[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&kpg[(0) + 3]))
                                : "r"(page_ids_addr + (unsigned int)((pg + s) % 8 * 16)));
                        }
                        if (s >= lag) {
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&vpg[0])), "=r"(*reinterpret_cast<uint32_t*>(&vpg[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vpg[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vpg[(0) + 3]))
                                : "r"(page_ids_addr + (unsigned int)((pg + s - lag) % 8 * 16)));
                        }
                        if (kpg[0] < 0) {
                            kpg[0] = 0;
                        }
                        if (vpg[0] < 0) {
                            vpg[0] = 0;
                        }
                        if (kpg[1] < 0) {
                            kpg[1] = 0;
                        }
                        if (vpg[1] < 0) {
                            vpg[1] = 0;
                        }
                        if (kpg[2] < 0) {
                            kpg[2] = 0;
                        }
                        if (vpg[2] < 0) {
                            vpg[2] = 0;
                        }
                        if (kpg[3] < 0) {
                            kpg[3] = 0;
                        }
                        if (vpg[3] < 0) {
                            vpg[3] = 0;
                        }
                        int kpage0 = ((cta_rank == 1) ? kpg[1] : kpg[0]);
                        int kpage1 = ((cta_rank == 1) ? kpg[3] : kpg[2]);
                        mbarrier_wait_hint(raw_empty_addr + (raw_stage) * 8, _phase_raw_empty, 1000000);
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        int stage_addr = raw_k_addr + raw_stage * 22528;
                        if (elect_sync()) {
                            int nbytes = 0;
                            if (s < num_blocks_3) {
                                nbytes = nbytes + 8192 + 2 * sc_page;
                            }
                            if (s >= lag) {
                                nbytes = nbytes + 8192 + 4 * sc_page;
                            }
                            mbarrier_arrive_expect_tx(raw_full_addr + (raw_stage) * 8, nbytes);
                            if (s < num_blocks_3) {
                                int page_0 = kpage0;
                                tma_4d_gmem2smem(stage_addr, (&Kc), 0, 0, head_kv_3, page_0, raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 16384, (&KS), 0, 0, head_kv_3, page_0, raw_full_addr + (raw_stage) * 8);
                                int page_1 = kpage1;
                                tma_4d_gmem2smem(stage_addr + 4096, (&Kc), 0, 0, head_kv_3, page_1, raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 17408, (&KS), 0, 0, head_kv_3, page_1, raw_full_addr + (raw_stage) * 8);
                            }
                            if (s >= lag) {
                                tma_4d_gmem2smem(stage_addr + 8192, (&Vc), cta_rank * 32, 0, head_kv_3, vpg[0], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 18432, (&VS), 0, 0, head_kv_3, vpg[0], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 10240, (&Vc), cta_rank * 32, 0, head_kv_3, vpg[1], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 19456, (&VS), 0, 0, head_kv_3, vpg[1], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 12288, (&Vc), cta_rank * 32, 0, head_kv_3, vpg[2], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 20480, (&VS), 0, 0, head_kv_3, vpg[2], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 14336, (&Vc), cta_rank * 32, 0, head_kv_3, vpg[3], raw_full_addr + (raw_stage) * 8);
                                tma_4d_gmem2smem(stage_addr + 21504, (&VS), 0, 0, head_kv_3, vpg[3], raw_full_addr + (raw_stage) * 8);
                            }
                        }
                        raw_stage += 1;
                        if (raw_stage == 4) { raw_stage = 0; _phase_raw_empty ^= 1; }
                        __syncwarp();
                        if (lane < 4 && s + 6 < num_blocks_3) {
                            int flat_1 = 4 * (blk0_3 + (s + 6)) + lane;
                            if (flat_1 > max_pages_per_seq - 1) {
                                flat_1 = max_pages_per_seq - 1;
                            }
                            asm volatile("cp.async.ca.shared::cta.global [%0], [%1], 4;"
                                :: "r"(page_ids_addr + (unsigned int)((pg + (s + 6)) % 8 * 16 + lane * 4)), "l"(page_table_ptr + (batch_3 * max_pages_per_seq + flat_1)));
                        }
                        asm volatile("cp.async.commit_group;");
                    }
                    pg += num_blocks_3;
                }
                if (cta_rank == 0) {
                    mbarrier_wait_cluster_hint(work_empty_addr + (work_stage_3) * 8, _phase_work_empty, 10000000);
                    if (lane < 2) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (work_stage_3) * 8), "r"(lane), "r"((uint32_t)(16)) : "memory");
                    }
                    if (elect_sync()) {
                        asm volatile(
                            "fence.proxy.async.shared::cta;\n\t"
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                                " [%0], [%1];"
                            :: "r"(work_response_addr + work_stage_3 * 16 + 0 * 16), "r"(work_full_addr + work_stage_3 * 8)
                            : "memory");
                    }
                }
                mbarrier_wait(work_full_addr + (work_stage_3) * 8, _phase_work_full_3);
                uint32_t clc_valid_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(clc_valid_3)
                    : "r"(work_response_addr + work_stage_3 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_x_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_x_3)
                    : "r"(work_response_addr + work_stage_3 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_y_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_y_3)
                    : "r"(work_response_addr + work_stage_3 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_z_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_z_3)
                    : "r"(work_response_addr + work_stage_3 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (work_stage_3) * 8), "r"(0) : "memory");
                work_stage_3 += 1;
                if (work_stage_3 == 2) { work_stage_3 = 0; _phase_work_empty ^= 1; _phase_work_full_3 ^= 1; }
                if (clc_valid_3 == 0) {
                    break;
                }
                bx_3 = clc_x_3;
                by_3 = clc_y_3;
                bz_3 = clc_z_3;
            }
            asm volatile("cp.async.wait_group 0;");
        }
    }
    // ---- Role: mma1 ----
    if (warp == 14) {
        { // mma1_main
            unsigned int work_stage_4 = 0;
            unsigned int _phase_q_full_1 = 0;
            unsigned int _phase_kv_full_1 = 0;
            unsigned int _phase_s_empty_1 = 1;
            unsigned int _phase_p_full_1 = 0;
            unsigned int _phase_work_full_4 = 0;
            if (cta_rank == 0) {
                unsigned int q_stage_2 = 0;
                unsigned int k_stage_1 = 0;
                int bx_4 = blockIdx.x;
                int by_4 = blockIdx.y;
                int bz_4 = blockIdx.z;
                int qk_gen_1 = 0;
                int pv_gen_1 = 0;
                #pragma unroll 1
                while (true) {
                    int tile_m_4 = bx_4 / 2;
                    int hg_tile_4 = tile_m_4 % (heads_per_group / HG);
                    int qo_tile_4 = tile_m_4 / (heads_per_group / HG);
                    int head_kv_4 = by_4;
                    int batch_4 = bz_4;
                    int seq_off_q_4 = cu_seq_lens_q[batch_4];
                    int seq_len_q_4 = cu_seq_lens_q[batch_4 + 1] - seq_off_q_4;
                    int seq_len_kv_4 = seq_lens_kv_ptr[batch_4];
                    int q0_4 = qo_tile_4 * 64;
                    int visible_4 = seq_len_kv_4;
                    int first_visible_4 = seq_len_kv_4;
                    int num_blocks_4 = (visible_4 + 256 - 1) / 256;
                    if (q0_4 >= seq_len_q_4 || visible_4 <= 0) {
                        num_blocks_4 = 0;
                    }
                    int n_full_4 = first_visible_4 / 256;
                    if (n_full_4 < 0) {
                        n_full_4 = 0;
                    }
                    int blk0_4 = 0;
                    int n_lead_4 = 0;
                    if (num_blocks_4 > 0) {
                        int last_q1_4 = q0_4 + 64;
                        if (last_q1_4 > seq_len_q_4) {
                            last_q1_4 = seq_len_q_4;
                        }
                        int lo_first_4 = vw_starts[seq_off_q_4 + q0_4];
                        int lo_last_4 = vw_starts[seq_off_q_4 + last_q1_4 - 1];
                        int hi_first_4 = vw_ends[seq_off_q_4 + q0_4] + 1;
                        int hi_last_4 = vw_ends[seq_off_q_4 + last_q1_4 - 1] + 1;
                        if (hi_first_4 > seq_len_kv_4) {
                            hi_first_4 = seq_len_kv_4;
                        }
                        if (hi_last_4 > seq_len_kv_4) {
                            hi_last_4 = seq_len_kv_4;
                        }
                        blk0_4 = lo_first_4 / 256;
                        num_blocks_4 = (hi_last_4 + 256 - 1) / 256 - blk0_4;
                        if (num_blocks_4 < 0) {
                            num_blocks_4 = 0;
                        }
                        n_lead_4 = (lo_last_4 + 256 - 1) / 256 - blk0_4;
                        n_full_4 = hi_first_4 / 256 - blk0_4;
                        if (n_lead_4 > num_blocks_4) {
                            n_lead_4 = num_blocks_4;
                        }
                        if (n_full_4 > num_blocks_4) {
                            n_full_4 = num_blocks_4;
                        }
                        if (n_full_4 < n_lead_4) {
                            n_full_4 = n_lead_4;
                        }
                    }
                    int head_q0_4 = head_kv_4 * heads_per_group + hg_tile_4 * HG;
                    if (num_blocks_4 > 0) {
                        mbarrier_wait_cluster_hint(q_full_addr + (q_stage_2) * 8, _phase_q_full_1, 10000000);
                        int lead_n_1 = ((num_blocks_4 > 1) ? 2 : 1);
                        #pragma unroll 1
                        for (int lead_iter_1 = 0; lead_iter_1 < lead_n_1; lead_iter_1++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_hint(s_empty_addr + 8, _phase_s_empty_1, 1000000);
                            _phase_s_empty_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_2 = make_warp_uniform((((smem_q_addr) >> 4) & 0x7FFF) + (q_stage_2) * 1024);
                            int b_lo_3 = make_warp_uniform((((smem_k_addr) >> 4) & 0x7FFF) + (k_stage_1 * 4 + 1) * 512);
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
                    "mov.b32 id, 807403536;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 4;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_2), "r"(b_lo_3), "r"(tmem_scores_1), "r"(0) : "memory");
                            elect_commit_cg2_multicast(s_full_addr + 8, (uint16_t)(3));
                            qk_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 4) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                        #pragma unroll 1
                        for (int n_iter_5 = 0; n_iter_5 < num_blocks_4 - 2; n_iter_5++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_hint(p_full_addr + 8, _phase_p_full_1, 1000000);
                            _phase_p_full_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_4 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x2000000) + (k_stage_1 * 4 + 2 + 1) * 512;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0x80004020;\n\t"
                    "mov.b32 id, 807469072;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(b_lo_4), "r"(tmem_probs_1), "r"(((n_iter_5 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr + 8, (uint16_t)(3));
                            mbarrier_wait_hint(s_empty_addr + 8, _phase_s_empty_1, 1000000);
                            _phase_s_empty_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_3 = make_warp_uniform((((smem_q_addr) >> 4) & 0x7FFF) + (q_stage_2) * 1024);
                            int b_lo_1_1 = make_warp_uniform((((smem_k_addr) >> 4) & 0x7FFF) + (k_stage_1 * 4 + 1) * 512);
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
                    "mov.b32 id, 807403536;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 4;\n\t"
                    "add.u32 blo, blo, 4;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(a_lo_3), "r"(b_lo_1_1), "r"(tmem_scores_1), "r"(0) : "memory");
                            elect_commit_cg2_multicast(s_full_addr + 8, (uint16_t)(3));
                            qk_gen_1 += 1;
                            pv_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 4) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                        elect_commit_cg2_multicast(q_empty_addr + (q_stage_2) * 8, (uint16_t)(3));
                        q_stage_2 += 1;
                        if (q_stage_2 == 2) { q_stage_2 = 0; _phase_q_full_1 ^= 1; }
                        #pragma unroll 1
                        for (int tail_iter_1 = 0; tail_iter_1 < lead_n_1; tail_iter_1++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_hint(p_full_addr + 8, _phase_p_full_1, 1000000);
                            _phase_p_full_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_5 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x2000000) + (k_stage_1 * 4 + 2 + 1) * 512;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0x80004020;\n\t"
                    "mov.b32 id, 807469072;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 16;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(b_lo_5), "r"(tmem_probs_1), "r"(((((num_blocks_4 - lead_n_1 + tail_iter_1 == 0) ? 1 : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr + 8, (uint16_t)(3));
                            pv_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 4) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                    }
                    mbarrier_wait(work_full_addr + (work_stage_4) * 8, _phase_work_full_4);
                    uint32_t clc_valid_4 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %0, 1, 0, p1;\n\t"
                        "}\n"
                        : "=r"(clc_valid_4)
                        : "r"(work_response_addr + work_stage_4 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_x_4 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_x_4)
                        : "r"(work_response_addr + work_stage_4 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_y_4 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_y_4)
                        : "r"(work_response_addr + work_stage_4 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_z_4 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_z_4)
                        : "r"(work_response_addr + work_stage_4 * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (work_stage_4) * 8), "r"(0) : "memory");
                    work_stage_4 += 1;
                    if (work_stage_4 == 2) { work_stage_4 = 0; _phase_work_full_4 ^= 1; }
                    if (clc_valid_4 == 0) {
                        break;
                    }
                    bx_4 = clc_x_4;
                    by_4 = clc_y_4;
                    bz_4 = clc_z_4;
                }
            }
        }
    }
    // ---- Role: idle ----
    if (warp == 15) {
        // idle — no tasks assigned
    }
    // ---- Role: expander ----
    if (warp >= 16 && warp <= 19) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 64;");
        { // expander_main
            int row_2 = warp % 4 * 32 + lane;
            unsigned int cv_stage = 0;
            unsigned int raw_stage_1 = 0;
            unsigned int work_stage_5 = 0;
            int bx_5 = blockIdx.x;
            int by_5 = blockIdx.y;
            int bz_5 = blockIdx.z;
            int kp = row_2 / 64;
            int kr = row_2 % 64;
            int sc_row = ((num_heads_kv == 1) ? 8 : 16);
            sc_row = 8;
            unsigned int _phase_raw_full = 0;
            unsigned int _phase_kv_empty = 1;
            unsigned int _phase_work_full_5 = 0;
            #pragma unroll 1
            while (true) {
                int tile_m_5 = bx_5 / 2;
                int hg_tile_5 = tile_m_5 % (heads_per_group / HG);
                int qo_tile_5 = tile_m_5 / (heads_per_group / HG);
                int head_kv_5 = by_5;
                int batch_5 = bz_5;
                int seq_off_q_5 = cu_seq_lens_q[batch_5];
                int seq_len_q_5 = cu_seq_lens_q[batch_5 + 1] - seq_off_q_5;
                int seq_len_kv_5 = seq_lens_kv_ptr[batch_5];
                int q0_5 = qo_tile_5 * 64;
                int visible_5 = seq_len_kv_5;
                int first_visible_5 = seq_len_kv_5;
                int num_blocks_5 = (visible_5 + 256 - 1) / 256;
                if (q0_5 >= seq_len_q_5 || visible_5 <= 0) {
                    num_blocks_5 = 0;
                }
                int n_full_5 = first_visible_5 / 256;
                if (n_full_5 < 0) {
                    n_full_5 = 0;
                }
                int blk0_5 = 0;
                int n_lead_5 = 0;
                if (num_blocks_5 > 0) {
                    int last_q1_5 = q0_5 + 64;
                    if (last_q1_5 > seq_len_q_5) {
                        last_q1_5 = seq_len_q_5;
                    }
                    int lo_first_5 = vw_starts[seq_off_q_5 + q0_5];
                    int lo_last_5 = vw_starts[seq_off_q_5 + last_q1_5 - 1];
                    int hi_first_5 = vw_ends[seq_off_q_5 + q0_5] + 1;
                    int hi_last_5 = vw_ends[seq_off_q_5 + last_q1_5 - 1] + 1;
                    if (hi_first_5 > seq_len_kv_5) {
                        hi_first_5 = seq_len_kv_5;
                    }
                    if (hi_last_5 > seq_len_kv_5) {
                        hi_last_5 = seq_len_kv_5;
                    }
                    blk0_5 = lo_first_5 / 256;
                    num_blocks_5 = (hi_last_5 + 256 - 1) / 256 - blk0_5;
                    if (num_blocks_5 < 0) {
                        num_blocks_5 = 0;
                    }
                    n_lead_5 = (lo_last_5 + 256 - 1) / 256 - blk0_5;
                    n_full_5 = hi_first_5 / 256 - blk0_5;
                    if (n_lead_5 > num_blocks_5) {
                        n_lead_5 = num_blocks_5;
                    }
                    if (n_full_5 > num_blocks_5) {
                        n_full_5 = num_blocks_5;
                    }
                    if (n_full_5 < n_lead_5) {
                        n_full_5 = n_lead_5;
                    }
                }
                int head_q0_5 = head_kv_5 * heads_per_group + hg_tile_5 * HG;
                if (num_blocks_5 > 0) {
                    int sc_sel = ((num_heads_kv == 1) ? 0 : head_kv_5 % 2 * 8);
                    sc_sel = 0;
                    int lag_1 = ((num_blocks_5 > 1) ? 2 : 1);
                    #pragma unroll 1
                    for (int s_1 = 0; s_1 < num_blocks_5 + lag_1; s_1++) {
                        mbarrier_wait(raw_full_addr + (raw_stage_1) * 8, _phase_raw_full);
                        mbarrier_wait(kv_empty_addr + (cv_stage) * 8, _phase_kv_empty);
                        if (s_1 < num_blocks_5) {
                            unsigned int ks[2];
                            asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&ks[0])), "=r"(*reinterpret_cast<uint32_t*>(&ks[(0) + 1]))
                                : "r"(raw_ks_addr + raw_stage_1 * 22528 + (unsigned int)(kp * 1024 + kr * sc_row + sc_sel)));
                            unsigned int wk0[4];
                            unsigned int wk1[4];
                            unsigned int wk2[4];
                            unsigned int wk3[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wk0[0])), "=r"(*reinterpret_cast<uint32_t*>(&wk0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wk0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wk0[(0) + 3]))
                                : "r"((raw_k_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 * 64 ^ (row_2 * 64 >> 7 & 3) << 4))));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wk1[0])), "=r"(*reinterpret_cast<uint32_t*>(&wk1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wk1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wk1[(0) + 3]))
                                : "r"((raw_k_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 * 64 + 16 ^ (row_2 * 64 + 16 >> 7 & 3) << 4))));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wk2[0])), "=r"(*reinterpret_cast<uint32_t*>(&wk2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wk2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wk2[(0) + 3]))
                                : "r"((raw_k_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 * 64 + 32 ^ (row_2 * 64 + 32 >> 7 & 3) << 4))));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wk3[0])), "=r"(*reinterpret_cast<uint32_t*>(&wk3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wk3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wk3[(0) + 3]))
                                : "r"((raw_k_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 * 64 + 48 ^ (row_2 * 64 + 48 >> 7 & 3) << 4))));
                            unsigned int word_0 = ks[0];
                            unsigned int e[8];
                            {
                                uint16_t _qmul4_pair_0_sb0 = (uint16_t)((word_0) & 0xFFu);
                                uint16_t _qmul4_pair_0_s0 = (uint16_t)(_qmul4_pair_0_sb0 | (_qmul4_pair_0_sb0 << 8));
                                uint16_t _qmul4_pair_0_sb1 = (uint16_t)((word_0 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_0_s1 = (uint16_t)(_qmul4_pair_0_sb1 | (_qmul4_pair_0_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e[0]), "=&r"(e[1]), "=&r"(e[2]), "=&r"(e[3]), "=&r"(e[4]), "=&r"(e[5]), "=&r"(e[6]), "=&r"(e[7])
                                    : "h"(_qmul4_pair_0_s0), "h"(_qmul4_pair_0_s1), "r"(wk0[0]), "r"(wk0[1]), "r"(wk0[2]), "r"(wk0[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 ^ (kr * 128 >> 7 & 7) << 4))), "r"(e[0]), "r"(e[1]), "r"(e[2]), "r"(e[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 16 ^ (kr * 128 + 16 >> 7 & 7) << 4))), "r"(e[4]), "r"(e[5]), "r"(e[6]), "r"(e[7]) : "memory");
                            unsigned int word_1 = ks[0] >> 16;
                            unsigned int e_0[8];
                            {
                                uint16_t _qmul4_pair_1_sb0 = (uint16_t)((word_1) & 0xFFu);
                                uint16_t _qmul4_pair_1_s0 = (uint16_t)(_qmul4_pair_1_sb0 | (_qmul4_pair_1_sb0 << 8));
                                uint16_t _qmul4_pair_1_sb1 = (uint16_t)((word_1 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_1_s1 = (uint16_t)(_qmul4_pair_1_sb1 | (_qmul4_pair_1_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_0[0]), "=&r"(e_0[1]), "=&r"(e_0[2]), "=&r"(e_0[3]), "=&r"(e_0[4]), "=&r"(e_0[5]), "=&r"(e_0[6]), "=&r"(e_0[7])
                                    : "h"(_qmul4_pair_1_s0), "h"(_qmul4_pair_1_s1), "r"(wk1[0]), "r"(wk1[1]), "r"(wk1[2]), "r"(wk1[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 32 ^ (kr * 128 + 32 >> 7 & 7) << 4))), "r"(e_0[0]), "r"(e_0[1]), "r"(e_0[2]), "r"(e_0[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 48 ^ (kr * 128 + 48 >> 7 & 7) << 4))), "r"(e_0[4]), "r"(e_0[5]), "r"(e_0[6]), "r"(e_0[7]) : "memory");
                            unsigned int word_2 = ks[1];
                            unsigned int e_1[8];
                            {
                                uint16_t _qmul4_pair_2_sb0 = (uint16_t)((word_2) & 0xFFu);
                                uint16_t _qmul4_pair_2_s0 = (uint16_t)(_qmul4_pair_2_sb0 | (_qmul4_pair_2_sb0 << 8));
                                uint16_t _qmul4_pair_2_sb1 = (uint16_t)((word_2 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_2_s1 = (uint16_t)(_qmul4_pair_2_sb1 | (_qmul4_pair_2_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_1[0]), "=&r"(e_1[1]), "=&r"(e_1[2]), "=&r"(e_1[3]), "=&r"(e_1[4]), "=&r"(e_1[5]), "=&r"(e_1[6]), "=&r"(e_1[7])
                                    : "h"(_qmul4_pair_2_s0), "h"(_qmul4_pair_2_s1), "r"(wk2[0]), "r"(wk2[1]), "r"(wk2[2]), "r"(wk2[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 64 ^ (kr * 128 + 64 >> 7 & 7) << 4))), "r"(e_1[0]), "r"(e_1[1]), "r"(e_1[2]), "r"(e_1[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 80 ^ (kr * 128 + 80 >> 7 & 7) << 4))), "r"(e_1[4]), "r"(e_1[5]), "r"(e_1[6]), "r"(e_1[7]) : "memory");
                            unsigned int word_3 = ks[1] >> 16;
                            unsigned int e_2[8];
                            {
                                uint16_t _qmul4_pair_3_sb0 = (uint16_t)((word_3) & 0xFFu);
                                uint16_t _qmul4_pair_3_s0 = (uint16_t)(_qmul4_pair_3_sb0 | (_qmul4_pair_3_sb0 << 8));
                                uint16_t _qmul4_pair_3_sb1 = (uint16_t)((word_3 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_3_s1 = (uint16_t)(_qmul4_pair_3_sb1 | (_qmul4_pair_3_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_2[0]), "=&r"(e_2[1]), "=&r"(e_2[2]), "=&r"(e_2[3]), "=&r"(e_2[4]), "=&r"(e_2[5]), "=&r"(e_2[6]), "=&r"(e_2[7])
                                    : "h"(_qmul4_pair_3_s0), "h"(_qmul4_pair_3_s1), "r"(wk3[0]), "r"(wk3[1]), "r"(wk3[2]), "r"(wk3[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 96 ^ (kr * 128 + 96 >> 7 & 7) << 4))), "r"(e_2[0]), "r"(e_2[1]), "r"(e_2[2]), "r"(e_2[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_k_addr + (cv_stage * 4 + (unsigned int)kp) * 8192 + (unsigned int)(kr * 128 + 112 ^ (kr * 128 + 112 >> 7 & 7) << 4))), "r"(e_2[4]), "r"(e_2[5]), "r"(e_2[6]), "r"(e_2[7]) : "memory");
                        }
                        if (s_1 >= lag_1) {
                            unsigned int vs0[1];
                            unsigned int vs1[1];
                            unsigned int wv0[4];
                            unsigned int wv1[4];
                            unsigned int wv2[4];
                            unsigned int wv3[4];
                            unsigned int vg_0[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&vg_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&vg_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vg_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vg_0[(0) + 3]))
                                : "r"(raw_vs_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 / 64 * 1024 + kr / 4 * 32 + cta_rank * 16)));
                            unsigned int vsel_0 = (unsigned int)(kr % 4 * 17 + 64);
                            uint32_t vlo_0;
                            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(vlo_0) : "r"(vg_0[0]), "r"(vg_0[1]), "r"(vsel_0));
                            uint32_t vhi_0;
                            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(vhi_0) : "r"(vg_0[2]), "r"(vg_0[3]), "r"(vsel_0));
                            uint32_t _prmt_4;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_4) : "r"(vlo_0), "r"(vhi_0));
                            vs0[0] = _prmt_4;
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wv0[0])), "=r"(*reinterpret_cast<uint32_t*>(&wv0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wv0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wv0[(0) + 3]))
                                : "r"((raw_v_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 * 32 ^ (row_2 * 32 >> 7 & 1) << 4))));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wv1[0])), "=r"(*reinterpret_cast<uint32_t*>(&wv1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wv1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wv1[(0) + 3]))
                                : "r"((raw_v_addr + raw_stage_1 * 22528 + (unsigned int)(row_2 * 32 + 16 ^ (row_2 * 32 + 16 >> 7 & 1) << 4))));
                            unsigned int vg_1[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&vg_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&vg_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&vg_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&vg_1[(0) + 3]))
                                : "r"(raw_vs_addr + raw_stage_1 * 22528 + (unsigned int)((2 + row_2 / 64) * 1024 + kr / 4 * 32 + cta_rank * 16)));
                            unsigned int vsel_1 = (unsigned int)(kr % 4 * 17 + 64);
                            uint32_t vlo_1;
                            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(vlo_1) : "r"(vg_1[0]), "r"(vg_1[1]), "r"(vsel_1));
                            uint32_t vhi_1;
                            asm("prmt.b32 %0, %1, %2, %3;" : "=r"(vhi_1) : "r"(vg_1[2]), "r"(vg_1[3]), "r"(vsel_1));
                            uint32_t _prmt_5;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(_prmt_5) : "r"(vlo_1), "r"(vhi_1));
                            vs1[0] = _prmt_5;
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wv2[0])), "=r"(*reinterpret_cast<uint32_t*>(&wv2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wv2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wv2[(0) + 3]))
                                : "r"((raw_v_addr + raw_stage_1 * 22528 + (unsigned int)((128 + row_2) * 32 ^ ((128 + row_2) * 32 >> 7 & 1) << 4))));
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&wv3[0])), "=r"(*reinterpret_cast<uint32_t*>(&wv3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&wv3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&wv3[(0) + 3]))
                                : "r"((raw_v_addr + raw_stage_1 * 22528 + (unsigned int)((128 + row_2) * 32 + 16 ^ ((128 + row_2) * 32 + 16 >> 7 & 1) << 4))));
                            unsigned int word_4 = vs0[0];
                            unsigned int e_3[8];
                            {
                                uint16_t _qmul4_pair_6_sb0 = (uint16_t)((word_4) & 0xFFu);
                                uint16_t _qmul4_pair_6_s0 = (uint16_t)(_qmul4_pair_6_sb0 | (_qmul4_pair_6_sb0 << 8));
                                uint16_t _qmul4_pair_6_sb1 = (uint16_t)((word_4 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_6_s1 = (uint16_t)(_qmul4_pair_6_sb1 | (_qmul4_pair_6_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_3[0]), "=&r"(e_3[1]), "=&r"(e_3[2]), "=&r"(e_3[3]), "=&r"(e_3[4]), "=&r"(e_3[5]), "=&r"(e_3[6]), "=&r"(e_3[7])
                                    : "h"(_qmul4_pair_6_s0), "h"(_qmul4_pair_6_s1), "r"(wv0[0]), "r"(wv0[1]), "r"(wv0[2]), "r"(wv0[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 2) * 8192 + (unsigned int)(row_2 * 64 ^ (row_2 * 64 >> 7 & 3) << 4))), "r"(e_3[0]), "r"(e_3[1]), "r"(e_3[2]), "r"(e_3[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 2) * 8192 + (unsigned int)(row_2 * 64 + 16 ^ (row_2 * 64 + 16 >> 7 & 3) << 4))), "r"(e_3[4]), "r"(e_3[5]), "r"(e_3[6]), "r"(e_3[7]) : "memory");
                            unsigned int word_5 = vs0[0] >> 16;
                            unsigned int e_3_1[8];
                            {
                                uint16_t _qmul4_pair_7_sb0 = (uint16_t)((word_5) & 0xFFu);
                                uint16_t _qmul4_pair_7_s0 = (uint16_t)(_qmul4_pair_7_sb0 | (_qmul4_pair_7_sb0 << 8));
                                uint16_t _qmul4_pair_7_sb1 = (uint16_t)((word_5 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_7_s1 = (uint16_t)(_qmul4_pair_7_sb1 | (_qmul4_pair_7_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_3_1[0]), "=&r"(e_3_1[1]), "=&r"(e_3_1[2]), "=&r"(e_3_1[3]), "=&r"(e_3_1[4]), "=&r"(e_3_1[5]), "=&r"(e_3_1[6]), "=&r"(e_3_1[7])
                                    : "h"(_qmul4_pair_7_s0), "h"(_qmul4_pair_7_s1), "r"(wv1[0]), "r"(wv1[1]), "r"(wv1[2]), "r"(wv1[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 2) * 8192 + (unsigned int)(row_2 * 64 + 32 ^ (row_2 * 64 + 32 >> 7 & 3) << 4))), "r"(e_3_1[0]), "r"(e_3_1[1]), "r"(e_3_1[2]), "r"(e_3_1[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 2) * 8192 + (unsigned int)(row_2 * 64 + 48 ^ (row_2 * 64 + 48 >> 7 & 3) << 4))), "r"(e_3_1[4]), "r"(e_3_1[5]), "r"(e_3_1[6]), "r"(e_3_1[7]) : "memory");
                            unsigned int word_6 = vs1[0];
                            unsigned int e_4[8];
                            {
                                uint16_t _qmul4_pair_8_sb0 = (uint16_t)((word_6) & 0xFFu);
                                uint16_t _qmul4_pair_8_s0 = (uint16_t)(_qmul4_pair_8_sb0 | (_qmul4_pair_8_sb0 << 8));
                                uint16_t _qmul4_pair_8_sb1 = (uint16_t)((word_6 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_8_s1 = (uint16_t)(_qmul4_pair_8_sb1 | (_qmul4_pair_8_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_4[0]), "=&r"(e_4[1]), "=&r"(e_4[2]), "=&r"(e_4[3]), "=&r"(e_4[4]), "=&r"(e_4[5]), "=&r"(e_4[6]), "=&r"(e_4[7])
                                    : "h"(_qmul4_pair_8_s0), "h"(_qmul4_pair_8_s1), "r"(wv2[0]), "r"(wv2[1]), "r"(wv2[2]), "r"(wv2[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 3) * 8192 + (unsigned int)(row_2 * 64 ^ (row_2 * 64 >> 7 & 3) << 4))), "r"(e_4[0]), "r"(e_4[1]), "r"(e_4[2]), "r"(e_4[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 3) * 8192 + (unsigned int)(row_2 * 64 + 16 ^ (row_2 * 64 + 16 >> 7 & 3) << 4))), "r"(e_4[4]), "r"(e_4[5]), "r"(e_4[6]), "r"(e_4[7]) : "memory");
                            unsigned int word_7 = vs1[0] >> 16;
                            unsigned int e_5[8];
                            {
                                uint16_t _qmul4_pair_9_sb0 = (uint16_t)((word_7) & 0xFFu);
                                uint16_t _qmul4_pair_9_s0 = (uint16_t)(_qmul4_pair_9_sb0 | (_qmul4_pair_9_sb0 << 8));
                                uint16_t _qmul4_pair_9_sb1 = (uint16_t)((word_7 >> 8) & 0xFFu);
                                uint16_t _qmul4_pair_9_s1 = (uint16_t)(_qmul4_pair_9_sb1 | (_qmul4_pair_9_sb1 << 8));
                                asm volatile("{\n"
                                    ".reg .b8 b0, b1, b2, b3;\n"
                                    ".reg .b32 ah0, ah1, ah2, ah3, sh0, sh1;\n"
                                    ".reg .b16 e0, e1, e2, e3;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh0, %8;\n"
                                    "cvt.rn.f16x2.e4m3x2 sh1, %9;\n"
                                    "mov.b32 {b0, b1, b2, b3}, %10;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %0, {e0, e1};\n"
                                    "mov.b32 %1, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %11;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh0;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %2, {e0, e1};\n"
                                    "mov.b32 %3, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %12;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %4, {e0, e1};\n"
                                    "mov.b32 %5, {e2, e3};\n"
                                    "mov.b32 {b0, b1, b2, b3}, %13;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah0, b0;\n"
                                    "mul.rn.f16x2 ah0, ah0, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e0, ah0;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah1, b1;\n"
                                    "mul.rn.f16x2 ah1, ah1, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e1, ah1;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah2, b2;\n"
                                    "mul.rn.f16x2 ah2, ah2, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e2, ah2;\n"
                                    "cvt.rn.f16x2.e2m1x2 ah3, b3;\n"
                                    "mul.rn.f16x2 ah3, ah3, sh1;\n"
                                    "cvt.rn.satfinite.e4m3x2.f16x2 e3, ah3;\n"
                                    "mov.b32 %6, {e0, e1};\n"
                                    "mov.b32 %7, {e2, e3};\n"
                                    "}\n"
                                    : "=&r"(e_5[0]), "=&r"(e_5[1]), "=&r"(e_5[2]), "=&r"(e_5[3]), "=&r"(e_5[4]), "=&r"(e_5[5]), "=&r"(e_5[6]), "=&r"(e_5[7])
                                    : "h"(_qmul4_pair_9_s0), "h"(_qmul4_pair_9_s1), "r"(wv3[0]), "r"(wv3[1]), "r"(wv3[2]), "r"(wv3[3]));
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 3) * 8192 + (unsigned int)(row_2 * 64 + 32 ^ (row_2 * 64 + 32 >> 7 & 3) << 4))), "r"(e_5[0]), "r"(e_5[1]), "r"(e_5[2]), "r"(e_5[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_v_addr + (cv_stage * 4 + 3) * 8192 + (unsigned int)(row_2 * 64 + 48 ^ (row_2 * 64 + 48 >> 7 & 3) << 4))), "r"(e_5[4]), "r"(e_5[5]), "r"(e_5[6]), "r"(e_5[7]) : "memory");
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((kv_full_addr + (cv_stage) * 8) & 0xFEFFFFFF) : "memory");
                        mbarrier_arrive(raw_empty_addr + (raw_stage_1) * 8);
                        cv_stage += 1;
                        if (cv_stage == 4) { cv_stage = 0; _phase_kv_empty ^= 1; }
                        raw_stage_1 += 1;
                        if (raw_stage_1 == 4) { raw_stage_1 = 0; _phase_raw_full ^= 1; }
                    }
                }
                mbarrier_wait(work_full_addr + (work_stage_5) * 8, _phase_work_full_5);
                uint32_t clc_valid_5 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(clc_valid_5)
                    : "r"(work_response_addr + work_stage_5 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_x_5 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_x_5)
                    : "r"(work_response_addr + work_stage_5 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_y_5 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_y_5)
                    : "r"(work_response_addr + work_stage_5 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_z_5 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_z_5)
                    : "r"(work_response_addr + work_stage_5 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (work_stage_5) * 8), "r"(0) : "memory");
                work_stage_5 += 1;
                if (work_stage_5 == 2) { work_stage_5 = 0; _phase_work_full_5 ^= 1; }
                if (clc_valid_5 == 0) {
                    break;
                }
                bx_5 = clc_x_5;
                by_5 = clc_y_5;
                bz_5 = clc_z_5;
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;");
    asm volatile("barrier.cluster.wait.acquire.aligned;");

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
