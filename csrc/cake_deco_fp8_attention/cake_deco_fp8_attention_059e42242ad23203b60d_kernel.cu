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


__device__ __forceinline__ void fma_f32x2_inplace(float2* a, float2 b, float2 c) {
    unsigned long long r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
        : "=l"(r)
        : "l"(*(unsigned long long*)a), "l"(*(unsigned long long*)&b),
          "l"(*(unsigned long long*)&c));
    *(unsigned long long*)a = r;
}

__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    float2 r;
    asm("add.rn.ftz.f32x2 %0, %1, %2;"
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

__device__ __forceinline__ unsigned int __as_u32(__half2 v) {
    return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ __half2 __as_f16x2(unsigned int v) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(v);
    raw.y = static_cast<unsigned short>(v >> 16);
    return __half2(raw);
}

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_deco_fp8_attention_059e42242ad23203b60d(const __grid_constant__ CUtensorMap Q8, const __grid_constant__ CUtensorMap QC8, const __grid_constant__ CUtensorMap K8, const __grid_constant__ CUtensorMap KC8, const __grid_constant__ CUtensorMap V8, const __grid_constant__ CUtensorMap O, __nv_bfloat16* __restrict__ O_ptr, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_scale, float* __restrict__ v_mean_head, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int num_work, int is_causal, int is_varlen, int o_stride_b, int o_stride_s, int o_stride_h, float softmax_scale_log2)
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
    #define kv_empty_addr (mbar_base + 56)
    #define s_full_addr (mbar_base + 80)
    #define s_empty_addr (mbar_base + 96)
    #define p_full_addr (mbar_base + 112)
    #define pv_done_addr (mbar_base + 128)
    #define corr_sig_addr (mbar_base + 144)
    #define corr_done_addr (mbar_base + 160)
    #define work_full_addr (mbar_base + 176)
    #define work_empty_addr (mbar_base + 192)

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
    float* sScale = reinterpret_cast<float*>(smem_raw + 2048);
    const int sScale_addr = smem + 2048;
    float* sSum = reinterpret_cast<float*>(smem_raw + 3072);
    const int sSum_addr = smem + 3072;
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 4096);
    const int smem_q_addr = smem + 4096;
    uint8_t* smem_qc = reinterpret_cast<uint8_t*>(smem_raw + 20480);
    const int smem_qc_addr = smem + 20480;
    __nv_bfloat16* smem_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 53248);
    const int smem_o_addr = smem + 53248;
    uint8_t* smem_k0 = reinterpret_cast<uint8_t*>(smem_raw + 86016);
    const int smem_k0_addr = smem + 86016;
    uint8_t* smem_k1 = reinterpret_cast<uint8_t*>(smem_raw + 94208);
    const int smem_k1_addr = smem + 94208;
    uint8_t* smem_v0 = reinterpret_cast<uint8_t*>(smem_raw + 102400);
    const int smem_v0_addr = smem + 102400;
    uint8_t* smem_v1 = reinterpret_cast<uint8_t*>(smem_raw + 110592);
    const int smem_v1_addr = smem + 110592;
    uint8_t* smem_kc0 = reinterpret_cast<uint8_t*>(smem_raw + 118784);
    const int smem_kc0_addr = smem + 118784;
    uint8_t* smem_kc1 = reinterpret_cast<uint8_t*>(smem_raw + 122880);
    const int smem_kc1_addr = smem + 122880;

    // Mbarrier init (26 barriers at smem_raw[0..208))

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
            // kv_full: 3 barriers, init_count=2
            mbarrier_init(smem + 32, 2);
            mbarrier_init(smem + 40, 2);
            mbarrier_init(smem + 48, 2);
            // kv_empty: 3 barriers, init_count=2
            mbarrier_init(smem + 56, 2);
            mbarrier_init(smem + 64, 2);
            mbarrier_init(smem + 72, 2);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            // s_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 96, 256);
            mbarrier_init(smem + 104, 256);
            // p_full: 2 barriers, init_count=512
            mbarrier_init(smem + 112, 512);
            mbarrier_init(smem + 120, 512);
            // pv_done: 2 barriers, init_count=1
            mbarrier_init(smem + 128, 1);
            mbarrier_init(smem + 136, 1);
            // corr_sig: 2 barriers, init_count=128
            mbarrier_init(smem + 144, 128);
            mbarrier_init(smem + 152, 128);
            // corr_done: 2 barriers, init_count=128
            mbarrier_init(smem + 160, 128);
            mbarrier_init(smem + 168, 128);
            // --- pipeline 'work_pipe' ---
            // work_full: 2 barriers, init_count=1
            mbarrier_init(smem + 176, 1);
            mbarrier_init(smem + 184, 1);
            // work_empty: 2 barriers, init_count=896
            mbarrier_init(smem + 192, 896);
            mbarrier_init(smem + 200, 896);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 208);
    if (warp == 0) {
        int _tmem_hold = smem + 208;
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
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    }

    // ---- Role: softmax ----
    if (warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
        { // softmax_main
            int _uniform_0 = make_warp_uniform(warp / 4);
            int half = (int)_uniform_0;
            int tmem_s_off = make_warp_uniform(half * 128);
            int row = warp % 4 * 32 + lane;
            unsigned int lane_off = (unsigned int)(warp % 4 * 32 << 16);
            int s_base = taddr + (unsigned int)tmem_s_off + lane_off;
            int blk = 0;
            unsigned int work_stage = 0;
            int bx = blockIdx.x;
            unsigned int _phase_s_full = 0;
            unsigned int _phase_corr_done = 0;
            unsigned int _phase_work_full = 0;
            #pragma unroll 1
            while (true) {
                int cluster_work = bx / 2;
                int q_tiles = ((seqlen_q > 0) ? (seqlen_q + 255) / 256 : 1);
                int bh_total = num_work / q_tiles;
                int q_tile = ((is_causal != 0) ? q_tiles - 1 - cluster_work / bh_total : cluster_work % q_tiles);
                int bh_q = ((is_causal != 0) ? cluster_work % bh_total : cluster_work / q_tiles);
                int batch = bh_q / num_q_heads;
                int h_q = bh_q % num_q_heads;
                int group = num_q_heads / num_kv_heads;
                int bh_kv = batch * num_kv_heads + h_q / group;
                int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
                int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
                int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - cu_seqlens_kv[batch] : seqlen_kv);
                int q0 = q_tile * 256;
                int visible = s_kv;
                int first_visible = s_kv;
                if (is_causal != 0) {
                    int last_q = q0 + 256;
                    if (last_q > s_q) {
                        last_q = s_q;
                    }
                    visible = s_kv - s_q + last_q;
                    first_visible = s_kv - s_q + q0 + 1;
                    if (visible > s_kv) {
                        visible = s_kv;
                    }
                    if (first_visible > s_kv) {
                        first_visible = s_kv;
                    }
                }
                int num_blocks = (visible + 256 - 1) / 256;
                if (q0 >= s_q || visible <= 0) {
                    num_blocks = 0;
                }
                int n_full = first_visible / 256;
                if (n_full < 0) {
                    n_full = 0;
                }
                if (n_full > num_blocks) {
                    n_full = num_blocks;
                }
                int cta_tok0 = q0 + cta_rank * 128;
                int tok = cta_tok0 + row;
                int row_limit = s_kv;
                if (is_causal != 0) {
                    row_limit = tok + 1 + s_kv - s_q;
                    if (row_limit > s_kv) {
                        row_limit = s_kv;
                    }
                }
                float row_max = -CUDART_INF_F;
                float row_sum = 0.0f;
                if (num_blocks > 0) {
                    int q_blk_idx = cta_tok0 / 128;
                    int q_blk_safe = ((q_blk_idx < num_q_blocks) ? q_blk_idx : num_q_blocks - 1);
                    float sq = q_scale[bh_q * num_q_blocks + q_blk_safe];
                    float cq = softmax_scale_log2 * sq;
                    int kbase = bh_kv * num_kv_blocks;
                    alignas(8) float sv[128];
                    float head_max = -CUDART_INF_F;
                    mbarrier_wait(s_full_addr + (half) * 8, _phase_s_full);
                    _phase_s_full ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                    #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                    #endif
                    asm volatile(
                        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                        : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(head_max)
                        : "r"(s_base));
                    #pragma unroll 1
                    for (int n_iter = 0; n_iter < n_full; n_iter++) {
                        int kb_idx = n_iter * 2 + half;
                        int kb_safe = ((kb_idx < num_kv_blocks) ? kb_idx : num_kv_blocks - 1);
                        float c_tile = cq * k_scale[kbase + kb_safe];
                        float tile_max = -CUDART_INF_F;
                        float tm_1 = -CUDART_INF_F;
                        float tm_2 = -CUDART_INF_F;
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
                        asm volatile(
                            "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63]), "=f"(tm_1)
                            : "r"(s_base + 32));
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
                        asm volatile(
                            "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, [%65];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95]), "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127]), "=f"(tm_2)
                            : "r"(s_base + 64));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        tile_max = max_noftz(max_noftz(head_max, tm_1), tm_2);
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        float scaled_tile = tile_max * c_tile;
                        float chosen = row_max;
                        if (row_max == -CUDART_INF_F) {
                            chosen = scaled_tile;
                        } else if (scaled_tile - row_max > 0.8073549f) {
                            chosen = scaled_tile;
                        }
                        float c1024 = c_tile * 1024.0f;
                        float bias_m = ((chosen > -CUDART_INF_F) ? __fmaf_rn(23.0f - chosen, 1024.0f, 1.2582912e+07f) : 1.2582912e+07f);
                        float log_alpha = ((chosen == -CUDART_INF_F) ? -CUDART_INF_F : row_max - chosen);
                        float _exp2_0 = approx_exp2(log_alpha);
                        float alpha = ((log_alpha >= -0.8073549f) ? 1.0f : _exp2_0);
                        row_max = chosen;
                        sScale[half * 128 + row] = alpha;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
                        const float2 _fma_b2_1 = {c1024, c1024};
                        const float2 _fma_c2_2 = {bias_m, bias_m};
                        #pragma unroll
                        for (int _lf = 0; _lf < 64; _lf++)
                            fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_1, _fma_c2_2);
                        alignas(8) unsigned int pw[32];
                        unsigned int sh0 = 0;
                        unsigned int sh1 = 0;
                        unsigned int sh2 = 0;
                        unsigned int sh3 = 0;
                        float u0_0 = fmaxf(sv[0], 1.2582912e+07f);
                        float u1_0 = fmaxf(sv[1], 1.2582912e+07f);
                        float u2_0 = fmaxf(sv[2], 1.2582912e+07f);
                        float u3_0 = fmaxf(sv[3], 1.2582912e+07f);
                        uint32_t lo_0;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_0) : "r"(__as_u32(u0_0)), "r"(__as_u32(u1_0)));
                        uint32_t hi_0;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_0) : "r"(__as_u32(u2_0)), "r"(__as_u32(u3_0)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_4;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_4) : "r"(lo_0));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_5;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_5) : "r"(hi_0));
                        uint32_t _mov_b32_pack_u16x2_3;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_3) : "h"(_cvt_satfinite_e4m3x2_f16x2_4), "h"(_cvt_satfinite_e4m3x2_f16x2_5));
                        pw[0] = _mov_b32_pack_u16x2_3;
                        uint32_t s0_n_0;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_0) : "r"(sh0), "r"(lo_0));
                        sh0 = s0_n_0;
                        uint32_t s1_n_0;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_0) : "r"(sh1), "r"(hi_0));
                        sh1 = s1_n_0;
                        float u0_1 = fmaxf(sv[4], 1.2582912e+07f);
                        float u1_1 = fmaxf(sv[5], 1.2582912e+07f);
                        float u2_1 = fmaxf(sv[6], 1.2582912e+07f);
                        float u3_1 = fmaxf(sv[7], 1.2582912e+07f);
                        uint32_t lo_1;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_1) : "r"(__as_u32(u0_1)), "r"(__as_u32(u1_1)));
                        uint32_t hi_1;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_1) : "r"(__as_u32(u2_1)), "r"(__as_u32(u3_1)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_7;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_7) : "r"(lo_1));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_8;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_8) : "r"(hi_1));
                        uint32_t _mov_b32_pack_u16x2_6;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_6) : "h"(_cvt_satfinite_e4m3x2_f16x2_7), "h"(_cvt_satfinite_e4m3x2_f16x2_8));
                        pw[1] = _mov_b32_pack_u16x2_6;
                        uint32_t s0_n_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_1) : "r"(sh0), "r"(lo_1));
                        sh0 = s0_n_1;
                        uint32_t s1_n_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_1) : "r"(sh1), "r"(hi_1));
                        sh1 = s1_n_1;
                        float u0_2 = fmaxf(sv[8], 1.2582912e+07f);
                        float u1_2 = fmaxf(sv[9], 1.2582912e+07f);
                        float u2_2 = fmaxf(sv[10], 1.2582912e+07f);
                        float u3_2 = fmaxf(sv[11], 1.2582912e+07f);
                        uint32_t lo_2;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_2) : "r"(__as_u32(u0_2)), "r"(__as_u32(u1_2)));
                        uint32_t hi_2;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_2) : "r"(__as_u32(u2_2)), "r"(__as_u32(u3_2)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_10;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_10) : "r"(lo_2));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_11;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_11) : "r"(hi_2));
                        uint32_t _mov_b32_pack_u16x2_9;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_9) : "h"(_cvt_satfinite_e4m3x2_f16x2_10), "h"(_cvt_satfinite_e4m3x2_f16x2_11));
                        pw[2] = _mov_b32_pack_u16x2_9;
                        uint32_t s0_n_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_2) : "r"(sh0), "r"(lo_2));
                        sh0 = s0_n_2;
                        uint32_t s1_n_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_2) : "r"(sh1), "r"(hi_2));
                        sh1 = s1_n_2;
                        float u0_3 = fmaxf(sv[12], 1.2582912e+07f);
                        float u1_3 = fmaxf(sv[13], 1.2582912e+07f);
                        float u2_3 = fmaxf(sv[14], 1.2582912e+07f);
                        float u3_3 = fmaxf(sv[15], 1.2582912e+07f);
                        uint32_t lo_3;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_3) : "r"(__as_u32(u0_3)), "r"(__as_u32(u1_3)));
                        uint32_t hi_3;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_3) : "r"(__as_u32(u2_3)), "r"(__as_u32(u3_3)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_13;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_13) : "r"(lo_3));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_14;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_14) : "r"(hi_3));
                        uint32_t _mov_b32_pack_u16x2_12;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_12) : "h"(_cvt_satfinite_e4m3x2_f16x2_13), "h"(_cvt_satfinite_e4m3x2_f16x2_14));
                        pw[3] = _mov_b32_pack_u16x2_12;
                        uint32_t s0_n_3;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_3) : "r"(sh0), "r"(lo_3));
                        sh0 = s0_n_3;
                        uint32_t s1_n_3;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_3) : "r"(sh1), "r"(hi_3));
                        sh1 = s1_n_3;
                        float u0_4 = fmaxf(sv[16], 1.2582912e+07f);
                        float u1_4 = fmaxf(sv[17], 1.2582912e+07f);
                        float u2_4 = fmaxf(sv[18], 1.2582912e+07f);
                        float u3_4 = fmaxf(sv[19], 1.2582912e+07f);
                        uint32_t lo_4;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_4) : "r"(__as_u32(u0_4)), "r"(__as_u32(u1_4)));
                        uint32_t hi_4;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_4) : "r"(__as_u32(u2_4)), "r"(__as_u32(u3_4)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_16;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_16) : "r"(lo_4));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_17;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_17) : "r"(hi_4));
                        uint32_t _mov_b32_pack_u16x2_15;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_15) : "h"(_cvt_satfinite_e4m3x2_f16x2_16), "h"(_cvt_satfinite_e4m3x2_f16x2_17));
                        pw[4] = _mov_b32_pack_u16x2_15;
                        uint32_t s0_n_4;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_4) : "r"(sh0), "r"(lo_4));
                        sh0 = s0_n_4;
                        uint32_t s1_n_4;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_4) : "r"(sh1), "r"(hi_4));
                        sh1 = s1_n_4;
                        float u0_5 = fmaxf(sv[20], 1.2582912e+07f);
                        float u1_5 = fmaxf(sv[21], 1.2582912e+07f);
                        float u2_5 = fmaxf(sv[22], 1.2582912e+07f);
                        float u3_5 = fmaxf(sv[23], 1.2582912e+07f);
                        uint32_t lo_5;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_5) : "r"(__as_u32(u0_5)), "r"(__as_u32(u1_5)));
                        uint32_t hi_5;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_5) : "r"(__as_u32(u2_5)), "r"(__as_u32(u3_5)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_19;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_19) : "r"(lo_5));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_20;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_20) : "r"(hi_5));
                        uint32_t _mov_b32_pack_u16x2_18;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_18) : "h"(_cvt_satfinite_e4m3x2_f16x2_19), "h"(_cvt_satfinite_e4m3x2_f16x2_20));
                        pw[5] = _mov_b32_pack_u16x2_18;
                        uint32_t s0_n_5;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_5) : "r"(sh0), "r"(lo_5));
                        sh0 = s0_n_5;
                        uint32_t s1_n_5;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_5) : "r"(sh1), "r"(hi_5));
                        sh1 = s1_n_5;
                        float u0_6 = fmaxf(sv[24], 1.2582912e+07f);
                        float u1_6 = fmaxf(sv[25], 1.2582912e+07f);
                        float u2_6 = fmaxf(sv[26], 1.2582912e+07f);
                        float u3_6 = fmaxf(sv[27], 1.2582912e+07f);
                        uint32_t lo_6;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_6) : "r"(__as_u32(u0_6)), "r"(__as_u32(u1_6)));
                        uint32_t hi_6;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_6) : "r"(__as_u32(u2_6)), "r"(__as_u32(u3_6)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(lo_6));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(hi_6));
                        uint32_t _mov_b32_pack_u16x2_21;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_21) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
                        pw[6] = _mov_b32_pack_u16x2_21;
                        uint32_t s0_n_6;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_6) : "r"(sh0), "r"(lo_6));
                        sh0 = s0_n_6;
                        uint32_t s1_n_6;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_6) : "r"(sh1), "r"(hi_6));
                        sh1 = s1_n_6;
                        float u0_7 = fmaxf(sv[28], 1.2582912e+07f);
                        float u1_7 = fmaxf(sv[29], 1.2582912e+07f);
                        float u2_7 = fmaxf(sv[30], 1.2582912e+07f);
                        float u3_7 = fmaxf(sv[31], 1.2582912e+07f);
                        uint32_t lo_7;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_7) : "r"(__as_u32(u0_7)), "r"(__as_u32(u1_7)));
                        uint32_t hi_7;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_7) : "r"(__as_u32(u2_7)), "r"(__as_u32(u3_7)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_25;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_25) : "r"(lo_7));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_26;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_26) : "r"(hi_7));
                        uint32_t _mov_b32_pack_u16x2_24;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_24) : "h"(_cvt_satfinite_e4m3x2_f16x2_25), "h"(_cvt_satfinite_e4m3x2_f16x2_26));
                        pw[7] = _mov_b32_pack_u16x2_24;
                        uint32_t s0_n_7;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_7) : "r"(sh0), "r"(lo_7));
                        sh0 = s0_n_7;
                        uint32_t s1_n_7;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_7) : "r"(sh1), "r"(hi_7));
                        sh1 = s1_n_7;
                        float u0_8 = fmaxf(sv[32], 1.2582912e+07f);
                        float u1_8 = fmaxf(sv[33], 1.2582912e+07f);
                        float u2_8 = fmaxf(sv[34], 1.2582912e+07f);
                        float u3_8 = fmaxf(sv[35], 1.2582912e+07f);
                        uint32_t lo_8;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_8) : "r"(__as_u32(u0_8)), "r"(__as_u32(u1_8)));
                        uint32_t hi_8;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_8) : "r"(__as_u32(u2_8)), "r"(__as_u32(u3_8)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_28;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_28) : "r"(lo_8));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_29;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_29) : "r"(hi_8));
                        uint32_t _mov_b32_pack_u16x2_27;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_27) : "h"(_cvt_satfinite_e4m3x2_f16x2_28), "h"(_cvt_satfinite_e4m3x2_f16x2_29));
                        pw[8] = _mov_b32_pack_u16x2_27;
                        uint32_t s0_n_8;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_8) : "r"(sh0), "r"(lo_8));
                        sh0 = s0_n_8;
                        uint32_t s1_n_8;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_8) : "r"(sh1), "r"(hi_8));
                        sh1 = s1_n_8;
                        float u0_9 = fmaxf(sv[36], 1.2582912e+07f);
                        float u1_9 = fmaxf(sv[37], 1.2582912e+07f);
                        float u2_9 = fmaxf(sv[38], 1.2582912e+07f);
                        float u3_9 = fmaxf(sv[39], 1.2582912e+07f);
                        uint32_t lo_9;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_9) : "r"(__as_u32(u0_9)), "r"(__as_u32(u1_9)));
                        uint32_t hi_9;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_9) : "r"(__as_u32(u2_9)), "r"(__as_u32(u3_9)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_31;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_31) : "r"(lo_9));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_32;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_32) : "r"(hi_9));
                        uint32_t _mov_b32_pack_u16x2_30;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_30) : "h"(_cvt_satfinite_e4m3x2_f16x2_31), "h"(_cvt_satfinite_e4m3x2_f16x2_32));
                        pw[9] = _mov_b32_pack_u16x2_30;
                        uint32_t s0_n_9;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_9) : "r"(sh0), "r"(lo_9));
                        sh0 = s0_n_9;
                        uint32_t s1_n_9;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_9) : "r"(sh1), "r"(hi_9));
                        sh1 = s1_n_9;
                        float u0_10 = fmaxf(sv[40], 1.2582912e+07f);
                        float u1_10 = fmaxf(sv[41], 1.2582912e+07f);
                        float u2_10 = fmaxf(sv[42], 1.2582912e+07f);
                        float u3_10 = fmaxf(sv[43], 1.2582912e+07f);
                        uint32_t lo_10;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_10) : "r"(__as_u32(u0_10)), "r"(__as_u32(u1_10)));
                        uint32_t hi_10;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_10) : "r"(__as_u32(u2_10)), "r"(__as_u32(u3_10)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_34;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_34) : "r"(lo_10));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_35;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_35) : "r"(hi_10));
                        uint32_t _mov_b32_pack_u16x2_33;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_33) : "h"(_cvt_satfinite_e4m3x2_f16x2_34), "h"(_cvt_satfinite_e4m3x2_f16x2_35));
                        pw[10] = _mov_b32_pack_u16x2_33;
                        uint32_t s0_n_10;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_10) : "r"(sh0), "r"(lo_10));
                        sh0 = s0_n_10;
                        uint32_t s1_n_10;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_10) : "r"(sh1), "r"(hi_10));
                        sh1 = s1_n_10;
                        float u0_11 = fmaxf(sv[44], 1.2582912e+07f);
                        float u1_11 = fmaxf(sv[45], 1.2582912e+07f);
                        float u2_11 = fmaxf(sv[46], 1.2582912e+07f);
                        float u3_11 = fmaxf(sv[47], 1.2582912e+07f);
                        uint32_t lo_11;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_11) : "r"(__as_u32(u0_11)), "r"(__as_u32(u1_11)));
                        uint32_t hi_11;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_11) : "r"(__as_u32(u2_11)), "r"(__as_u32(u3_11)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_37;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_37) : "r"(lo_11));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_38;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_38) : "r"(hi_11));
                        uint32_t _mov_b32_pack_u16x2_36;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_36) : "h"(_cvt_satfinite_e4m3x2_f16x2_37), "h"(_cvt_satfinite_e4m3x2_f16x2_38));
                        pw[11] = _mov_b32_pack_u16x2_36;
                        uint32_t s0_n_11;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_11) : "r"(sh0), "r"(lo_11));
                        sh0 = s0_n_11;
                        uint32_t s1_n_11;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_11) : "r"(sh1), "r"(hi_11));
                        sh1 = s1_n_11;
                        float u0_12 = fmaxf(sv[48], 1.2582912e+07f);
                        float u1_12 = fmaxf(sv[49], 1.2582912e+07f);
                        float u2_12 = fmaxf(sv[50], 1.2582912e+07f);
                        float u3_12 = fmaxf(sv[51], 1.2582912e+07f);
                        uint32_t lo_12;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_12) : "r"(__as_u32(u0_12)), "r"(__as_u32(u1_12)));
                        uint32_t hi_12;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_12) : "r"(__as_u32(u2_12)), "r"(__as_u32(u3_12)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_40;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_40) : "r"(lo_12));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_41;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_41) : "r"(hi_12));
                        uint32_t _mov_b32_pack_u16x2_39;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_39) : "h"(_cvt_satfinite_e4m3x2_f16x2_40), "h"(_cvt_satfinite_e4m3x2_f16x2_41));
                        pw[12] = _mov_b32_pack_u16x2_39;
                        uint32_t s0_n_12;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_12) : "r"(sh0), "r"(lo_12));
                        sh0 = s0_n_12;
                        uint32_t s1_n_12;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_12) : "r"(sh1), "r"(hi_12));
                        sh1 = s1_n_12;
                        float u0_13 = fmaxf(sv[52], 1.2582912e+07f);
                        float u1_13 = fmaxf(sv[53], 1.2582912e+07f);
                        float u2_13 = fmaxf(sv[54], 1.2582912e+07f);
                        float u3_13 = fmaxf(sv[55], 1.2582912e+07f);
                        uint32_t lo_13;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_13) : "r"(__as_u32(u0_13)), "r"(__as_u32(u1_13)));
                        uint32_t hi_13;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_13) : "r"(__as_u32(u2_13)), "r"(__as_u32(u3_13)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_43;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_43) : "r"(lo_13));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_44;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_44) : "r"(hi_13));
                        uint32_t _mov_b32_pack_u16x2_42;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_42) : "h"(_cvt_satfinite_e4m3x2_f16x2_43), "h"(_cvt_satfinite_e4m3x2_f16x2_44));
                        pw[13] = _mov_b32_pack_u16x2_42;
                        uint32_t s0_n_13;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_13) : "r"(sh0), "r"(lo_13));
                        sh0 = s0_n_13;
                        uint32_t s1_n_13;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_13) : "r"(sh1), "r"(hi_13));
                        sh1 = s1_n_13;
                        float u0_14 = fmaxf(sv[56], 1.2582912e+07f);
                        float u1_14 = fmaxf(sv[57], 1.2582912e+07f);
                        float u2_14 = fmaxf(sv[58], 1.2582912e+07f);
                        float u3_14 = fmaxf(sv[59], 1.2582912e+07f);
                        uint32_t lo_14;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_14) : "r"(__as_u32(u0_14)), "r"(__as_u32(u1_14)));
                        uint32_t hi_14;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_14) : "r"(__as_u32(u2_14)), "r"(__as_u32(u3_14)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_46;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_46) : "r"(lo_14));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_47;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_47) : "r"(hi_14));
                        uint32_t _mov_b32_pack_u16x2_45;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_45) : "h"(_cvt_satfinite_e4m3x2_f16x2_46), "h"(_cvt_satfinite_e4m3x2_f16x2_47));
                        pw[14] = _mov_b32_pack_u16x2_45;
                        uint32_t s0_n_14;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_14) : "r"(sh0), "r"(lo_14));
                        sh0 = s0_n_14;
                        uint32_t s1_n_14;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_14) : "r"(sh1), "r"(hi_14));
                        sh1 = s1_n_14;
                        float u0_15 = fmaxf(sv[60], 1.2582912e+07f);
                        float u1_15 = fmaxf(sv[61], 1.2582912e+07f);
                        float u2_15 = fmaxf(sv[62], 1.2582912e+07f);
                        float u3_15 = fmaxf(sv[63], 1.2582912e+07f);
                        uint32_t lo_15;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_15) : "r"(__as_u32(u0_15)), "r"(__as_u32(u1_15)));
                        uint32_t hi_15;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_15) : "r"(__as_u32(u2_15)), "r"(__as_u32(u3_15)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_49;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_49) : "r"(lo_15));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_50;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_50) : "r"(hi_15));
                        uint32_t _mov_b32_pack_u16x2_48;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_48) : "h"(_cvt_satfinite_e4m3x2_f16x2_49), "h"(_cvt_satfinite_e4m3x2_f16x2_50));
                        pw[15] = _mov_b32_pack_u16x2_48;
                        uint32_t s0_n_15;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_15) : "r"(sh0), "r"(lo_15));
                        sh0 = s0_n_15;
                        uint32_t s1_n_15;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_15) : "r"(sh1), "r"(hi_15));
                        sh1 = s1_n_15;
                        float u0_16 = fmaxf(sv[64], 1.2582912e+07f);
                        float u1_16 = fmaxf(sv[65], 1.2582912e+07f);
                        float u2_16 = fmaxf(sv[66], 1.2582912e+07f);
                        float u3_16 = fmaxf(sv[67], 1.2582912e+07f);
                        uint32_t lo_16;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_16) : "r"(__as_u32(u0_16)), "r"(__as_u32(u1_16)));
                        uint32_t hi_16;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_16) : "r"(__as_u32(u2_16)), "r"(__as_u32(u3_16)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_52;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_52) : "r"(lo_16));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_53;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_53) : "r"(hi_16));
                        uint32_t _mov_b32_pack_u16x2_51;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_51) : "h"(_cvt_satfinite_e4m3x2_f16x2_52), "h"(_cvt_satfinite_e4m3x2_f16x2_53));
                        pw[16] = _mov_b32_pack_u16x2_51;
                        uint32_t s2_n_0;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_0) : "r"(sh2), "r"(lo_16));
                        sh2 = s2_n_0;
                        uint32_t s3_n_0;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_0) : "r"(sh3), "r"(hi_16));
                        sh3 = s3_n_0;
                        float u0_17 = fmaxf(sv[68], 1.2582912e+07f);
                        float u1_17 = fmaxf(sv[69], 1.2582912e+07f);
                        float u2_17 = fmaxf(sv[70], 1.2582912e+07f);
                        float u3_17 = fmaxf(sv[71], 1.2582912e+07f);
                        uint32_t lo_17;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_17) : "r"(__as_u32(u0_17)), "r"(__as_u32(u1_17)));
                        uint32_t hi_17;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_17) : "r"(__as_u32(u2_17)), "r"(__as_u32(u3_17)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_55;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_55) : "r"(lo_17));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_56;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_56) : "r"(hi_17));
                        uint32_t _mov_b32_pack_u16x2_54;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_54) : "h"(_cvt_satfinite_e4m3x2_f16x2_55), "h"(_cvt_satfinite_e4m3x2_f16x2_56));
                        pw[17] = _mov_b32_pack_u16x2_54;
                        uint32_t s2_n_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_1) : "r"(sh2), "r"(lo_17));
                        sh2 = s2_n_1;
                        uint32_t s3_n_1;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_1) : "r"(sh3), "r"(hi_17));
                        sh3 = s3_n_1;
                        float u0_18 = fmaxf(sv[72], 1.2582912e+07f);
                        float u1_18 = fmaxf(sv[73], 1.2582912e+07f);
                        float u2_18 = fmaxf(sv[74], 1.2582912e+07f);
                        float u3_18 = fmaxf(sv[75], 1.2582912e+07f);
                        uint32_t lo_18;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_18) : "r"(__as_u32(u0_18)), "r"(__as_u32(u1_18)));
                        uint32_t hi_18;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_18) : "r"(__as_u32(u2_18)), "r"(__as_u32(u3_18)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_58;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_58) : "r"(lo_18));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_59;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_59) : "r"(hi_18));
                        uint32_t _mov_b32_pack_u16x2_57;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_57) : "h"(_cvt_satfinite_e4m3x2_f16x2_58), "h"(_cvt_satfinite_e4m3x2_f16x2_59));
                        pw[18] = _mov_b32_pack_u16x2_57;
                        uint32_t s2_n_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_2) : "r"(sh2), "r"(lo_18));
                        sh2 = s2_n_2;
                        uint32_t s3_n_2;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_2) : "r"(sh3), "r"(hi_18));
                        sh3 = s3_n_2;
                        float u0_19 = fmaxf(sv[76], 1.2582912e+07f);
                        float u1_19 = fmaxf(sv[77], 1.2582912e+07f);
                        float u2_19 = fmaxf(sv[78], 1.2582912e+07f);
                        float u3_19 = fmaxf(sv[79], 1.2582912e+07f);
                        uint32_t lo_19;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_19) : "r"(__as_u32(u0_19)), "r"(__as_u32(u1_19)));
                        uint32_t hi_19;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_19) : "r"(__as_u32(u2_19)), "r"(__as_u32(u3_19)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_61;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_61) : "r"(lo_19));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_62;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_62) : "r"(hi_19));
                        uint32_t _mov_b32_pack_u16x2_60;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_60) : "h"(_cvt_satfinite_e4m3x2_f16x2_61), "h"(_cvt_satfinite_e4m3x2_f16x2_62));
                        pw[19] = _mov_b32_pack_u16x2_60;
                        uint32_t s2_n_3;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_3) : "r"(sh2), "r"(lo_19));
                        sh2 = s2_n_3;
                        uint32_t s3_n_3;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_3) : "r"(sh3), "r"(hi_19));
                        sh3 = s3_n_3;
                        float u0_20 = fmaxf(sv[80], 1.2582912e+07f);
                        float u1_20 = fmaxf(sv[81], 1.2582912e+07f);
                        float u2_20 = fmaxf(sv[82], 1.2582912e+07f);
                        float u3_20 = fmaxf(sv[83], 1.2582912e+07f);
                        uint32_t lo_20;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_20) : "r"(__as_u32(u0_20)), "r"(__as_u32(u1_20)));
                        uint32_t hi_20;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_20) : "r"(__as_u32(u2_20)), "r"(__as_u32(u3_20)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_64;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_64) : "r"(lo_20));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_65;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_65) : "r"(hi_20));
                        uint32_t _mov_b32_pack_u16x2_63;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_63) : "h"(_cvt_satfinite_e4m3x2_f16x2_64), "h"(_cvt_satfinite_e4m3x2_f16x2_65));
                        pw[20] = _mov_b32_pack_u16x2_63;
                        uint32_t s2_n_4;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_4) : "r"(sh2), "r"(lo_20));
                        sh2 = s2_n_4;
                        uint32_t s3_n_4;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_4) : "r"(sh3), "r"(hi_20));
                        sh3 = s3_n_4;
                        float u0_21 = fmaxf(sv[84], 1.2582912e+07f);
                        float u1_21 = fmaxf(sv[85], 1.2582912e+07f);
                        float u2_21 = fmaxf(sv[86], 1.2582912e+07f);
                        float u3_21 = fmaxf(sv[87], 1.2582912e+07f);
                        uint32_t lo_21;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_21) : "r"(__as_u32(u0_21)), "r"(__as_u32(u1_21)));
                        uint32_t hi_21;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_21) : "r"(__as_u32(u2_21)), "r"(__as_u32(u3_21)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_67;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_67) : "r"(lo_21));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_68;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_68) : "r"(hi_21));
                        uint32_t _mov_b32_pack_u16x2_66;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_66) : "h"(_cvt_satfinite_e4m3x2_f16x2_67), "h"(_cvt_satfinite_e4m3x2_f16x2_68));
                        pw[21] = _mov_b32_pack_u16x2_66;
                        uint32_t s2_n_5;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_5) : "r"(sh2), "r"(lo_21));
                        sh2 = s2_n_5;
                        uint32_t s3_n_5;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_5) : "r"(sh3), "r"(hi_21));
                        sh3 = s3_n_5;
                        float u0_22 = fmaxf(sv[88], 1.2582912e+07f);
                        float u1_22 = fmaxf(sv[89], 1.2582912e+07f);
                        float u2_22 = fmaxf(sv[90], 1.2582912e+07f);
                        float u3_22 = fmaxf(sv[91], 1.2582912e+07f);
                        uint32_t lo_22;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_22) : "r"(__as_u32(u0_22)), "r"(__as_u32(u1_22)));
                        uint32_t hi_22;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_22) : "r"(__as_u32(u2_22)), "r"(__as_u32(u3_22)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_70;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_70) : "r"(lo_22));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_71;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_71) : "r"(hi_22));
                        uint32_t _mov_b32_pack_u16x2_69;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_69) : "h"(_cvt_satfinite_e4m3x2_f16x2_70), "h"(_cvt_satfinite_e4m3x2_f16x2_71));
                        pw[22] = _mov_b32_pack_u16x2_69;
                        uint32_t s2_n_6;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_6) : "r"(sh2), "r"(lo_22));
                        sh2 = s2_n_6;
                        uint32_t s3_n_6;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_6) : "r"(sh3), "r"(hi_22));
                        sh3 = s3_n_6;
                        float u0_23 = fmaxf(sv[92], 1.2582912e+07f);
                        float u1_23 = fmaxf(sv[93], 1.2582912e+07f);
                        float u2_23 = fmaxf(sv[94], 1.2582912e+07f);
                        float u3_23 = fmaxf(sv[95], 1.2582912e+07f);
                        uint32_t lo_23;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_23) : "r"(__as_u32(u0_23)), "r"(__as_u32(u1_23)));
                        uint32_t hi_23;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_23) : "r"(__as_u32(u2_23)), "r"(__as_u32(u3_23)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_73;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_73) : "r"(lo_23));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_74;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_74) : "r"(hi_23));
                        uint32_t _mov_b32_pack_u16x2_72;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_72) : "h"(_cvt_satfinite_e4m3x2_f16x2_73), "h"(_cvt_satfinite_e4m3x2_f16x2_74));
                        pw[23] = _mov_b32_pack_u16x2_72;
                        uint32_t s2_n_7;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_7) : "r"(sh2), "r"(lo_23));
                        sh2 = s2_n_7;
                        uint32_t s3_n_7;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_7) : "r"(sh3), "r"(hi_23));
                        sh3 = s3_n_7;
                        float u0_24 = fmaxf(sv[96], 1.2582912e+07f);
                        float u1_24 = fmaxf(sv[97], 1.2582912e+07f);
                        float u2_24 = fmaxf(sv[98], 1.2582912e+07f);
                        float u3_24 = fmaxf(sv[99], 1.2582912e+07f);
                        uint32_t lo_24;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_24) : "r"(__as_u32(u0_24)), "r"(__as_u32(u1_24)));
                        uint32_t hi_24;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_24) : "r"(__as_u32(u2_24)), "r"(__as_u32(u3_24)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_76;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_76) : "r"(lo_24));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_77;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_77) : "r"(hi_24));
                        uint32_t _mov_b32_pack_u16x2_75;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_75) : "h"(_cvt_satfinite_e4m3x2_f16x2_76), "h"(_cvt_satfinite_e4m3x2_f16x2_77));
                        pw[24] = _mov_b32_pack_u16x2_75;
                        uint32_t s2_n_8;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_8) : "r"(sh2), "r"(lo_24));
                        sh2 = s2_n_8;
                        uint32_t s3_n_8;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_8) : "r"(sh3), "r"(hi_24));
                        sh3 = s3_n_8;
                        float u0_25 = fmaxf(sv[100], 1.2582912e+07f);
                        float u1_25 = fmaxf(sv[101], 1.2582912e+07f);
                        float u2_25 = fmaxf(sv[102], 1.2582912e+07f);
                        float u3_25 = fmaxf(sv[103], 1.2582912e+07f);
                        uint32_t lo_25;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_25) : "r"(__as_u32(u0_25)), "r"(__as_u32(u1_25)));
                        uint32_t hi_25;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_25) : "r"(__as_u32(u2_25)), "r"(__as_u32(u3_25)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_79;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_79) : "r"(lo_25));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_80;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_80) : "r"(hi_25));
                        uint32_t _mov_b32_pack_u16x2_78;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_78) : "h"(_cvt_satfinite_e4m3x2_f16x2_79), "h"(_cvt_satfinite_e4m3x2_f16x2_80));
                        pw[25] = _mov_b32_pack_u16x2_78;
                        uint32_t s2_n_9;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_9) : "r"(sh2), "r"(lo_25));
                        sh2 = s2_n_9;
                        uint32_t s3_n_9;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_9) : "r"(sh3), "r"(hi_25));
                        sh3 = s3_n_9;
                        float u0_26 = fmaxf(sv[104], 1.2582912e+07f);
                        float u1_26 = fmaxf(sv[105], 1.2582912e+07f);
                        float u2_26 = fmaxf(sv[106], 1.2582912e+07f);
                        float u3_26 = fmaxf(sv[107], 1.2582912e+07f);
                        uint32_t lo_26;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_26) : "r"(__as_u32(u0_26)), "r"(__as_u32(u1_26)));
                        uint32_t hi_26;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_26) : "r"(__as_u32(u2_26)), "r"(__as_u32(u3_26)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_82;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_82) : "r"(lo_26));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_83;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_83) : "r"(hi_26));
                        uint32_t _mov_b32_pack_u16x2_81;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_81) : "h"(_cvt_satfinite_e4m3x2_f16x2_82), "h"(_cvt_satfinite_e4m3x2_f16x2_83));
                        pw[26] = _mov_b32_pack_u16x2_81;
                        uint32_t s2_n_10;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_10) : "r"(sh2), "r"(lo_26));
                        sh2 = s2_n_10;
                        uint32_t s3_n_10;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_10) : "r"(sh3), "r"(hi_26));
                        sh3 = s3_n_10;
                        float u0_27 = fmaxf(sv[108], 1.2582912e+07f);
                        float u1_27 = fmaxf(sv[109], 1.2582912e+07f);
                        float u2_27 = fmaxf(sv[110], 1.2582912e+07f);
                        float u3_27 = fmaxf(sv[111], 1.2582912e+07f);
                        uint32_t lo_27;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_27) : "r"(__as_u32(u0_27)), "r"(__as_u32(u1_27)));
                        uint32_t hi_27;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_27) : "r"(__as_u32(u2_27)), "r"(__as_u32(u3_27)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_85;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_85) : "r"(lo_27));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_86;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_86) : "r"(hi_27));
                        uint32_t _mov_b32_pack_u16x2_84;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_84) : "h"(_cvt_satfinite_e4m3x2_f16x2_85), "h"(_cvt_satfinite_e4m3x2_f16x2_86));
                        pw[27] = _mov_b32_pack_u16x2_84;
                        uint32_t s2_n_11;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_11) : "r"(sh2), "r"(lo_27));
                        sh2 = s2_n_11;
                        uint32_t s3_n_11;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_11) : "r"(sh3), "r"(hi_27));
                        sh3 = s3_n_11;
                        float u0_28 = fmaxf(sv[112], 1.2582912e+07f);
                        float u1_28 = fmaxf(sv[113], 1.2582912e+07f);
                        float u2_28 = fmaxf(sv[114], 1.2582912e+07f);
                        float u3_28 = fmaxf(sv[115], 1.2582912e+07f);
                        uint32_t lo_28;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_28) : "r"(__as_u32(u0_28)), "r"(__as_u32(u1_28)));
                        uint32_t hi_28;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_28) : "r"(__as_u32(u2_28)), "r"(__as_u32(u3_28)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_88;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_88) : "r"(lo_28));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_89;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_89) : "r"(hi_28));
                        uint32_t _mov_b32_pack_u16x2_87;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_87) : "h"(_cvt_satfinite_e4m3x2_f16x2_88), "h"(_cvt_satfinite_e4m3x2_f16x2_89));
                        pw[28] = _mov_b32_pack_u16x2_87;
                        uint32_t s2_n_12;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_12) : "r"(sh2), "r"(lo_28));
                        sh2 = s2_n_12;
                        uint32_t s3_n_12;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_12) : "r"(sh3), "r"(hi_28));
                        sh3 = s3_n_12;
                        float u0_29 = fmaxf(sv[116], 1.2582912e+07f);
                        float u1_29 = fmaxf(sv[117], 1.2582912e+07f);
                        float u2_29 = fmaxf(sv[118], 1.2582912e+07f);
                        float u3_29 = fmaxf(sv[119], 1.2582912e+07f);
                        uint32_t lo_29;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_29) : "r"(__as_u32(u0_29)), "r"(__as_u32(u1_29)));
                        uint32_t hi_29;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_29) : "r"(__as_u32(u2_29)), "r"(__as_u32(u3_29)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_91;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_91) : "r"(lo_29));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_92;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_92) : "r"(hi_29));
                        uint32_t _mov_b32_pack_u16x2_90;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_90) : "h"(_cvt_satfinite_e4m3x2_f16x2_91), "h"(_cvt_satfinite_e4m3x2_f16x2_92));
                        pw[29] = _mov_b32_pack_u16x2_90;
                        uint32_t s2_n_13;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_13) : "r"(sh2), "r"(lo_29));
                        sh2 = s2_n_13;
                        uint32_t s3_n_13;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_13) : "r"(sh3), "r"(hi_29));
                        sh3 = s3_n_13;
                        float u0_30 = fmaxf(sv[120], 1.2582912e+07f);
                        float u1_30 = fmaxf(sv[121], 1.2582912e+07f);
                        float u2_30 = fmaxf(sv[122], 1.2582912e+07f);
                        float u3_30 = fmaxf(sv[123], 1.2582912e+07f);
                        uint32_t lo_30;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_30) : "r"(__as_u32(u0_30)), "r"(__as_u32(u1_30)));
                        uint32_t hi_30;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_30) : "r"(__as_u32(u2_30)), "r"(__as_u32(u3_30)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_94;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_94) : "r"(lo_30));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_95;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_95) : "r"(hi_30));
                        uint32_t _mov_b32_pack_u16x2_93;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_93) : "h"(_cvt_satfinite_e4m3x2_f16x2_94), "h"(_cvt_satfinite_e4m3x2_f16x2_95));
                        pw[30] = _mov_b32_pack_u16x2_93;
                        uint32_t s2_n_14;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_14) : "r"(sh2), "r"(lo_30));
                        sh2 = s2_n_14;
                        uint32_t s3_n_14;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_14) : "r"(sh3), "r"(hi_30));
                        sh3 = s3_n_14;
                        float u0_31 = fmaxf(sv[124], 1.2582912e+07f);
                        float u1_31 = fmaxf(sv[125], 1.2582912e+07f);
                        float u2_31 = fmaxf(sv[126], 1.2582912e+07f);
                        float u3_31 = fmaxf(sv[127], 1.2582912e+07f);
                        uint32_t lo_31;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_31) : "r"(__as_u32(u0_31)), "r"(__as_u32(u1_31)));
                        uint32_t hi_31;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_31) : "r"(__as_u32(u2_31)), "r"(__as_u32(u3_31)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_97;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_97) : "r"(lo_31));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_98;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_98) : "r"(hi_31));
                        uint32_t _mov_b32_pack_u16x2_96;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_96) : "h"(_cvt_satfinite_e4m3x2_f16x2_97), "h"(_cvt_satfinite_e4m3x2_f16x2_98));
                        pw[31] = _mov_b32_pack_u16x2_96;
                        uint32_t s2_n_15;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_15) : "r"(sh2), "r"(lo_31));
                        sh2 = s2_n_15;
                        uint32_t s3_n_15;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_15) : "r"(sh3), "r"(hi_31));
                        sh3 = s3_n_15;
                        float2 f_s0 = __half22float2(__as_f16x2(sh0));
                        float2 f_s1 = __half22float2(__as_f16x2(sh1));
                        float2 f_s2 = __half22float2(__as_f16x2(sh2));
                        float2 f_s3 = __half22float2(__as_f16x2(sh3));
                        float2 block_sum = add_f32x2(add_f32x2(f_s0, f_s1), add_f32x2(f_s2, f_s3));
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
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(head_max)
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
                        row_sum = __fmaf_rn(row_sum, alpha, block_sum.x) + block_sum.y;
                        blk += 1;
                        row_max = row_max;
                        row_sum = row_sum;
                    }
                    #pragma unroll 1
                    for (int n_iter_1 = n_full; n_iter_1 < num_blocks; n_iter_1++) {
                        int kb_idx_1 = n_iter_1 * 2 + half;
                        int kb_safe_1 = ((kb_idx_1 < num_kv_blocks) ? kb_idx_1 : num_kv_blocks - 1);
                        float c_tile_1 = cq * k_scale[kbase + kb_safe_1];
                        float tile_max_1 = -CUDART_INF_F;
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
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        int valid_count = row_limit - (n_iter_1 * 256 + half * 128);
                        if (valid_count < 0) {
                            valid_count = 0;
                        }
                        if (valid_count < 128) {
                            uint32_t _thresh_mask_99;
                            {
                                int _lim_100 = valid_count;
                                if (_lim_100 <= 0) { _thresh_mask_99 = 0u; }
                                else if (_lim_100 >= 32) { _thresh_mask_99 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_99) : "r"(_lim_100));
                                }
                            }
                            if (!(_thresh_mask_99 & (1u << 0))) sv[0] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 1))) sv[1] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 2))) sv[2] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 3))) sv[3] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 4))) sv[4] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 5))) sv[5] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 6))) sv[6] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 7))) sv[7] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 8))) sv[8] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 9))) sv[9] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 10))) sv[10] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 11))) sv[11] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 12))) sv[12] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 13))) sv[13] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 14))) sv[14] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 15))) sv[15] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 16))) sv[16] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 17))) sv[17] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 18))) sv[18] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 19))) sv[19] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 20))) sv[20] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 21))) sv[21] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 22))) sv[22] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 23))) sv[23] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 24))) sv[24] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 25))) sv[25] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 26))) sv[26] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 27))) sv[27] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 28))) sv[28] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 29))) sv[29] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 30))) sv[30] = -CUDART_INF_F;
                            if (!(_thresh_mask_99 & (1u << 31))) sv[31] = -CUDART_INF_F;
                            uint32_t _thresh_mask_101;
                            {
                                int _lim_102 = valid_count - 32;
                                if (_lim_102 <= 0) { _thresh_mask_101 = 0u; }
                                else if (_lim_102 >= 32) { _thresh_mask_101 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_101) : "r"(_lim_102));
                                }
                            }
                            if (!(_thresh_mask_101 & (1u << 0))) sv[32] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 1))) sv[33] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 2))) sv[34] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 3))) sv[35] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 4))) sv[36] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 5))) sv[37] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 6))) sv[38] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 7))) sv[39] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 8))) sv[40] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 9))) sv[41] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 10))) sv[42] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 11))) sv[43] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 12))) sv[44] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 13))) sv[45] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 14))) sv[46] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 15))) sv[47] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 16))) sv[48] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 17))) sv[49] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 18))) sv[50] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 19))) sv[51] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 20))) sv[52] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 21))) sv[53] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 22))) sv[54] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 23))) sv[55] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 24))) sv[56] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 25))) sv[57] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 26))) sv[58] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 27))) sv[59] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 28))) sv[60] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 29))) sv[61] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 30))) sv[62] = -CUDART_INF_F;
                            if (!(_thresh_mask_101 & (1u << 31))) sv[63] = -CUDART_INF_F;
                            uint32_t _thresh_mask_103;
                            {
                                int _lim_104 = valid_count - 64;
                                if (_lim_104 <= 0) { _thresh_mask_103 = 0u; }
                                else if (_lim_104 >= 32) { _thresh_mask_103 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_103) : "r"(_lim_104));
                                }
                            }
                            if (!(_thresh_mask_103 & (1u << 0))) sv[64] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 1))) sv[65] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 2))) sv[66] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 3))) sv[67] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 4))) sv[68] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 5))) sv[69] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 6))) sv[70] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 7))) sv[71] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 8))) sv[72] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 9))) sv[73] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 10))) sv[74] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 11))) sv[75] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 12))) sv[76] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 13))) sv[77] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 14))) sv[78] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 15))) sv[79] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 16))) sv[80] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 17))) sv[81] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 18))) sv[82] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 19))) sv[83] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 20))) sv[84] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 21))) sv[85] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 22))) sv[86] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 23))) sv[87] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 24))) sv[88] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 25))) sv[89] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 26))) sv[90] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 27))) sv[91] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 28))) sv[92] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 29))) sv[93] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 30))) sv[94] = -CUDART_INF_F;
                            if (!(_thresh_mask_103 & (1u << 31))) sv[95] = -CUDART_INF_F;
                            uint32_t _thresh_mask_105;
                            {
                                int _lim_106 = valid_count - 96;
                                if (_lim_106 <= 0) { _thresh_mask_105 = 0u; }
                                else if (_lim_106 >= 32) { _thresh_mask_105 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_105) : "r"(_lim_106));
                                }
                            }
                            if (!(_thresh_mask_105 & (1u << 0))) sv[96] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 1))) sv[97] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 2))) sv[98] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 3))) sv[99] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 4))) sv[100] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 5))) sv[101] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 6))) sv[102] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 7))) sv[103] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 8))) sv[104] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 9))) sv[105] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 10))) sv[106] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 11))) sv[107] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 12))) sv[108] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 13))) sv[109] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 14))) sv[110] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 15))) sv[111] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 16))) sv[112] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 17))) sv[113] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 18))) sv[114] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 19))) sv[115] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 20))) sv[116] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 21))) sv[117] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 22))) sv[118] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 23))) sv[119] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 24))) sv[120] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 25))) sv[121] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 26))) sv[122] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 27))) sv[123] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 28))) sv[124] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 29))) sv[125] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 30))) sv[126] = -CUDART_INF_F;
                            if (!(_thresh_mask_105 & (1u << 31))) sv[127] = -CUDART_INF_F;
                        }
                        float2 _reg_reduce_max2_108 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_108);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_108);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_108);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_108);
                        float _reg_array_reduce_107 = row_max_reduce(_reg_reduce_max2_108);
                        tile_max_1 = _reg_array_reduce_107;
                        float scaled_tile_1 = tile_max_1 * c_tile_1;
                        float chosen_1 = row_max;
                        if (row_max == -CUDART_INF_F) {
                            chosen_1 = scaled_tile_1;
                        } else if (scaled_tile_1 - row_max > 0.8073549f) {
                            chosen_1 = scaled_tile_1;
                        }
                        float c1024_1 = c_tile_1 * 1024.0f;
                        float bias_m_1 = ((chosen_1 > -CUDART_INF_F) ? __fmaf_rn(23.0f - chosen_1, 1024.0f, 1.2582912e+07f) : 1.2582912e+07f);
                        float log_alpha_1 = ((chosen_1 == -CUDART_INF_F) ? -CUDART_INF_F : row_max - chosen_1);
                        float _exp2_109 = approx_exp2(log_alpha_1);
                        float alpha_1 = ((log_alpha_1 >= -0.8073549f) ? 1.0f : _exp2_109);
                        row_max = chosen_1;
                        sScale[half * 128 + row] = alpha_1;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
                        const float2 _fma_b2_110 = {c1024_1, c1024_1};
                        const float2 _fma_c2_111 = {bias_m_1, bias_m_1};
                        #pragma unroll
                        for (int _lf = 0; _lf < 64; _lf++)
                            fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_110, _fma_c2_111);
                        alignas(8) unsigned int pw_1[32];
                        unsigned int sh0_1 = 0;
                        unsigned int sh1_1 = 0;
                        unsigned int sh2_1 = 0;
                        unsigned int sh3_1 = 0;
                        float u0_32 = fmaxf(sv[0], 1.2582912e+07f);
                        float u1_32 = fmaxf(sv[1], 1.2582912e+07f);
                        float u2_32 = fmaxf(sv[2], 1.2582912e+07f);
                        float u3_32 = fmaxf(sv[3], 1.2582912e+07f);
                        uint32_t lo_32;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_32) : "r"(__as_u32(u0_32)), "r"(__as_u32(u1_32)));
                        uint32_t hi_32;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_32) : "r"(__as_u32(u2_32)), "r"(__as_u32(u3_32)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_113;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_113) : "r"(lo_32));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_114;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_114) : "r"(hi_32));
                        uint32_t _mov_b32_pack_u16x2_112;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_112) : "h"(_cvt_satfinite_e4m3x2_f16x2_113), "h"(_cvt_satfinite_e4m3x2_f16x2_114));
                        pw_1[0] = _mov_b32_pack_u16x2_112;
                        uint32_t s0_n_16;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_16) : "r"(sh0_1), "r"(lo_32));
                        sh0_1 = s0_n_16;
                        uint32_t s1_n_16;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_16) : "r"(sh1_1), "r"(hi_32));
                        sh1_1 = s1_n_16;
                        float u0_33 = fmaxf(sv[4], 1.2582912e+07f);
                        float u1_33 = fmaxf(sv[5], 1.2582912e+07f);
                        float u2_33 = fmaxf(sv[6], 1.2582912e+07f);
                        float u3_33 = fmaxf(sv[7], 1.2582912e+07f);
                        uint32_t lo_33;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_33) : "r"(__as_u32(u0_33)), "r"(__as_u32(u1_33)));
                        uint32_t hi_33;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_33) : "r"(__as_u32(u2_33)), "r"(__as_u32(u3_33)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_116;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_116) : "r"(lo_33));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_117;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_117) : "r"(hi_33));
                        uint32_t _mov_b32_pack_u16x2_115;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_115) : "h"(_cvt_satfinite_e4m3x2_f16x2_116), "h"(_cvt_satfinite_e4m3x2_f16x2_117));
                        pw_1[1] = _mov_b32_pack_u16x2_115;
                        uint32_t s0_n_17;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_17) : "r"(sh0_1), "r"(lo_33));
                        sh0_1 = s0_n_17;
                        uint32_t s1_n_17;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_17) : "r"(sh1_1), "r"(hi_33));
                        sh1_1 = s1_n_17;
                        float u0_34 = fmaxf(sv[8], 1.2582912e+07f);
                        float u1_34 = fmaxf(sv[9], 1.2582912e+07f);
                        float u2_34 = fmaxf(sv[10], 1.2582912e+07f);
                        float u3_34 = fmaxf(sv[11], 1.2582912e+07f);
                        uint32_t lo_34;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_34) : "r"(__as_u32(u0_34)), "r"(__as_u32(u1_34)));
                        uint32_t hi_34;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_34) : "r"(__as_u32(u2_34)), "r"(__as_u32(u3_34)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_119;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_119) : "r"(lo_34));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_120;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_120) : "r"(hi_34));
                        uint32_t _mov_b32_pack_u16x2_118;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_118) : "h"(_cvt_satfinite_e4m3x2_f16x2_119), "h"(_cvt_satfinite_e4m3x2_f16x2_120));
                        pw_1[2] = _mov_b32_pack_u16x2_118;
                        uint32_t s0_n_18;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_18) : "r"(sh0_1), "r"(lo_34));
                        sh0_1 = s0_n_18;
                        uint32_t s1_n_18;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_18) : "r"(sh1_1), "r"(hi_34));
                        sh1_1 = s1_n_18;
                        float u0_35 = fmaxf(sv[12], 1.2582912e+07f);
                        float u1_35 = fmaxf(sv[13], 1.2582912e+07f);
                        float u2_35 = fmaxf(sv[14], 1.2582912e+07f);
                        float u3_35 = fmaxf(sv[15], 1.2582912e+07f);
                        uint32_t lo_35;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_35) : "r"(__as_u32(u0_35)), "r"(__as_u32(u1_35)));
                        uint32_t hi_35;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_35) : "r"(__as_u32(u2_35)), "r"(__as_u32(u3_35)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_122;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_122) : "r"(lo_35));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_123;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_123) : "r"(hi_35));
                        uint32_t _mov_b32_pack_u16x2_121;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_121) : "h"(_cvt_satfinite_e4m3x2_f16x2_122), "h"(_cvt_satfinite_e4m3x2_f16x2_123));
                        pw_1[3] = _mov_b32_pack_u16x2_121;
                        uint32_t s0_n_19;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_19) : "r"(sh0_1), "r"(lo_35));
                        sh0_1 = s0_n_19;
                        uint32_t s1_n_19;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_19) : "r"(sh1_1), "r"(hi_35));
                        sh1_1 = s1_n_19;
                        float u0_36 = fmaxf(sv[16], 1.2582912e+07f);
                        float u1_36 = fmaxf(sv[17], 1.2582912e+07f);
                        float u2_36 = fmaxf(sv[18], 1.2582912e+07f);
                        float u3_36 = fmaxf(sv[19], 1.2582912e+07f);
                        uint32_t lo_36;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_36) : "r"(__as_u32(u0_36)), "r"(__as_u32(u1_36)));
                        uint32_t hi_36;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_36) : "r"(__as_u32(u2_36)), "r"(__as_u32(u3_36)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_125;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_125) : "r"(lo_36));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_126;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_126) : "r"(hi_36));
                        uint32_t _mov_b32_pack_u16x2_124;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_124) : "h"(_cvt_satfinite_e4m3x2_f16x2_125), "h"(_cvt_satfinite_e4m3x2_f16x2_126));
                        pw_1[4] = _mov_b32_pack_u16x2_124;
                        uint32_t s0_n_20;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_20) : "r"(sh0_1), "r"(lo_36));
                        sh0_1 = s0_n_20;
                        uint32_t s1_n_20;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_20) : "r"(sh1_1), "r"(hi_36));
                        sh1_1 = s1_n_20;
                        float u0_37 = fmaxf(sv[20], 1.2582912e+07f);
                        float u1_37 = fmaxf(sv[21], 1.2582912e+07f);
                        float u2_37 = fmaxf(sv[22], 1.2582912e+07f);
                        float u3_37 = fmaxf(sv[23], 1.2582912e+07f);
                        uint32_t lo_37;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_37) : "r"(__as_u32(u0_37)), "r"(__as_u32(u1_37)));
                        uint32_t hi_37;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_37) : "r"(__as_u32(u2_37)), "r"(__as_u32(u3_37)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_128;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_128) : "r"(lo_37));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_129;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_129) : "r"(hi_37));
                        uint32_t _mov_b32_pack_u16x2_127;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_127) : "h"(_cvt_satfinite_e4m3x2_f16x2_128), "h"(_cvt_satfinite_e4m3x2_f16x2_129));
                        pw_1[5] = _mov_b32_pack_u16x2_127;
                        uint32_t s0_n_21;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_21) : "r"(sh0_1), "r"(lo_37));
                        sh0_1 = s0_n_21;
                        uint32_t s1_n_21;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_21) : "r"(sh1_1), "r"(hi_37));
                        sh1_1 = s1_n_21;
                        float u0_38 = fmaxf(sv[24], 1.2582912e+07f);
                        float u1_38 = fmaxf(sv[25], 1.2582912e+07f);
                        float u2_38 = fmaxf(sv[26], 1.2582912e+07f);
                        float u3_38 = fmaxf(sv[27], 1.2582912e+07f);
                        uint32_t lo_38;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_38) : "r"(__as_u32(u0_38)), "r"(__as_u32(u1_38)));
                        uint32_t hi_38;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_38) : "r"(__as_u32(u2_38)), "r"(__as_u32(u3_38)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_131;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_131) : "r"(lo_38));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_132;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_132) : "r"(hi_38));
                        uint32_t _mov_b32_pack_u16x2_130;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_130) : "h"(_cvt_satfinite_e4m3x2_f16x2_131), "h"(_cvt_satfinite_e4m3x2_f16x2_132));
                        pw_1[6] = _mov_b32_pack_u16x2_130;
                        uint32_t s0_n_22;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_22) : "r"(sh0_1), "r"(lo_38));
                        sh0_1 = s0_n_22;
                        uint32_t s1_n_22;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_22) : "r"(sh1_1), "r"(hi_38));
                        sh1_1 = s1_n_22;
                        float u0_39 = fmaxf(sv[28], 1.2582912e+07f);
                        float u1_39 = fmaxf(sv[29], 1.2582912e+07f);
                        float u2_39 = fmaxf(sv[30], 1.2582912e+07f);
                        float u3_39 = fmaxf(sv[31], 1.2582912e+07f);
                        uint32_t lo_39;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_39) : "r"(__as_u32(u0_39)), "r"(__as_u32(u1_39)));
                        uint32_t hi_39;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_39) : "r"(__as_u32(u2_39)), "r"(__as_u32(u3_39)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_134;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_134) : "r"(lo_39));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_135;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_135) : "r"(hi_39));
                        uint32_t _mov_b32_pack_u16x2_133;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_133) : "h"(_cvt_satfinite_e4m3x2_f16x2_134), "h"(_cvt_satfinite_e4m3x2_f16x2_135));
                        pw_1[7] = _mov_b32_pack_u16x2_133;
                        uint32_t s0_n_23;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_23) : "r"(sh0_1), "r"(lo_39));
                        sh0_1 = s0_n_23;
                        uint32_t s1_n_23;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_23) : "r"(sh1_1), "r"(hi_39));
                        sh1_1 = s1_n_23;
                        float u0_40 = fmaxf(sv[32], 1.2582912e+07f);
                        float u1_40 = fmaxf(sv[33], 1.2582912e+07f);
                        float u2_40 = fmaxf(sv[34], 1.2582912e+07f);
                        float u3_40 = fmaxf(sv[35], 1.2582912e+07f);
                        uint32_t lo_40;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_40) : "r"(__as_u32(u0_40)), "r"(__as_u32(u1_40)));
                        uint32_t hi_40;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_40) : "r"(__as_u32(u2_40)), "r"(__as_u32(u3_40)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_137;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_137) : "r"(lo_40));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_138;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_138) : "r"(hi_40));
                        uint32_t _mov_b32_pack_u16x2_136;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_136) : "h"(_cvt_satfinite_e4m3x2_f16x2_137), "h"(_cvt_satfinite_e4m3x2_f16x2_138));
                        pw_1[8] = _mov_b32_pack_u16x2_136;
                        uint32_t s0_n_24;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_24) : "r"(sh0_1), "r"(lo_40));
                        sh0_1 = s0_n_24;
                        uint32_t s1_n_24;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_24) : "r"(sh1_1), "r"(hi_40));
                        sh1_1 = s1_n_24;
                        float u0_41 = fmaxf(sv[36], 1.2582912e+07f);
                        float u1_41 = fmaxf(sv[37], 1.2582912e+07f);
                        float u2_41 = fmaxf(sv[38], 1.2582912e+07f);
                        float u3_41 = fmaxf(sv[39], 1.2582912e+07f);
                        uint32_t lo_41;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_41) : "r"(__as_u32(u0_41)), "r"(__as_u32(u1_41)));
                        uint32_t hi_41;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_41) : "r"(__as_u32(u2_41)), "r"(__as_u32(u3_41)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_140;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_140) : "r"(lo_41));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_141;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_141) : "r"(hi_41));
                        uint32_t _mov_b32_pack_u16x2_139;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_139) : "h"(_cvt_satfinite_e4m3x2_f16x2_140), "h"(_cvt_satfinite_e4m3x2_f16x2_141));
                        pw_1[9] = _mov_b32_pack_u16x2_139;
                        uint32_t s0_n_25;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_25) : "r"(sh0_1), "r"(lo_41));
                        sh0_1 = s0_n_25;
                        uint32_t s1_n_25;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_25) : "r"(sh1_1), "r"(hi_41));
                        sh1_1 = s1_n_25;
                        float u0_42 = fmaxf(sv[40], 1.2582912e+07f);
                        float u1_42 = fmaxf(sv[41], 1.2582912e+07f);
                        float u2_42 = fmaxf(sv[42], 1.2582912e+07f);
                        float u3_42 = fmaxf(sv[43], 1.2582912e+07f);
                        uint32_t lo_42;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_42) : "r"(__as_u32(u0_42)), "r"(__as_u32(u1_42)));
                        uint32_t hi_42;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_42) : "r"(__as_u32(u2_42)), "r"(__as_u32(u3_42)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_143;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_143) : "r"(lo_42));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_144;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_144) : "r"(hi_42));
                        uint32_t _mov_b32_pack_u16x2_142;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_142) : "h"(_cvt_satfinite_e4m3x2_f16x2_143), "h"(_cvt_satfinite_e4m3x2_f16x2_144));
                        pw_1[10] = _mov_b32_pack_u16x2_142;
                        uint32_t s0_n_26;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_26) : "r"(sh0_1), "r"(lo_42));
                        sh0_1 = s0_n_26;
                        uint32_t s1_n_26;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_26) : "r"(sh1_1), "r"(hi_42));
                        sh1_1 = s1_n_26;
                        float u0_43 = fmaxf(sv[44], 1.2582912e+07f);
                        float u1_43 = fmaxf(sv[45], 1.2582912e+07f);
                        float u2_43 = fmaxf(sv[46], 1.2582912e+07f);
                        float u3_43 = fmaxf(sv[47], 1.2582912e+07f);
                        uint32_t lo_43;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_43) : "r"(__as_u32(u0_43)), "r"(__as_u32(u1_43)));
                        uint32_t hi_43;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_43) : "r"(__as_u32(u2_43)), "r"(__as_u32(u3_43)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_146;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_146) : "r"(lo_43));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_147;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_147) : "r"(hi_43));
                        uint32_t _mov_b32_pack_u16x2_145;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_145) : "h"(_cvt_satfinite_e4m3x2_f16x2_146), "h"(_cvt_satfinite_e4m3x2_f16x2_147));
                        pw_1[11] = _mov_b32_pack_u16x2_145;
                        uint32_t s0_n_27;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_27) : "r"(sh0_1), "r"(lo_43));
                        sh0_1 = s0_n_27;
                        uint32_t s1_n_27;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_27) : "r"(sh1_1), "r"(hi_43));
                        sh1_1 = s1_n_27;
                        float u0_44 = fmaxf(sv[48], 1.2582912e+07f);
                        float u1_44 = fmaxf(sv[49], 1.2582912e+07f);
                        float u2_44 = fmaxf(sv[50], 1.2582912e+07f);
                        float u3_44 = fmaxf(sv[51], 1.2582912e+07f);
                        uint32_t lo_44;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_44) : "r"(__as_u32(u0_44)), "r"(__as_u32(u1_44)));
                        uint32_t hi_44;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_44) : "r"(__as_u32(u2_44)), "r"(__as_u32(u3_44)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_149;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_149) : "r"(lo_44));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_150;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_150) : "r"(hi_44));
                        uint32_t _mov_b32_pack_u16x2_148;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_148) : "h"(_cvt_satfinite_e4m3x2_f16x2_149), "h"(_cvt_satfinite_e4m3x2_f16x2_150));
                        pw_1[12] = _mov_b32_pack_u16x2_148;
                        uint32_t s0_n_28;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_28) : "r"(sh0_1), "r"(lo_44));
                        sh0_1 = s0_n_28;
                        uint32_t s1_n_28;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_28) : "r"(sh1_1), "r"(hi_44));
                        sh1_1 = s1_n_28;
                        float u0_45 = fmaxf(sv[52], 1.2582912e+07f);
                        float u1_45 = fmaxf(sv[53], 1.2582912e+07f);
                        float u2_45 = fmaxf(sv[54], 1.2582912e+07f);
                        float u3_45 = fmaxf(sv[55], 1.2582912e+07f);
                        uint32_t lo_45;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_45) : "r"(__as_u32(u0_45)), "r"(__as_u32(u1_45)));
                        uint32_t hi_45;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_45) : "r"(__as_u32(u2_45)), "r"(__as_u32(u3_45)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_152;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_152) : "r"(lo_45));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_153;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_153) : "r"(hi_45));
                        uint32_t _mov_b32_pack_u16x2_151;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_151) : "h"(_cvt_satfinite_e4m3x2_f16x2_152), "h"(_cvt_satfinite_e4m3x2_f16x2_153));
                        pw_1[13] = _mov_b32_pack_u16x2_151;
                        uint32_t s0_n_29;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_29) : "r"(sh0_1), "r"(lo_45));
                        sh0_1 = s0_n_29;
                        uint32_t s1_n_29;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_29) : "r"(sh1_1), "r"(hi_45));
                        sh1_1 = s1_n_29;
                        float u0_46 = fmaxf(sv[56], 1.2582912e+07f);
                        float u1_46 = fmaxf(sv[57], 1.2582912e+07f);
                        float u2_46 = fmaxf(sv[58], 1.2582912e+07f);
                        float u3_46 = fmaxf(sv[59], 1.2582912e+07f);
                        uint32_t lo_46;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_46) : "r"(__as_u32(u0_46)), "r"(__as_u32(u1_46)));
                        uint32_t hi_46;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_46) : "r"(__as_u32(u2_46)), "r"(__as_u32(u3_46)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_155;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_155) : "r"(lo_46));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_156;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_156) : "r"(hi_46));
                        uint32_t _mov_b32_pack_u16x2_154;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_154) : "h"(_cvt_satfinite_e4m3x2_f16x2_155), "h"(_cvt_satfinite_e4m3x2_f16x2_156));
                        pw_1[14] = _mov_b32_pack_u16x2_154;
                        uint32_t s0_n_30;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_30) : "r"(sh0_1), "r"(lo_46));
                        sh0_1 = s0_n_30;
                        uint32_t s1_n_30;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_30) : "r"(sh1_1), "r"(hi_46));
                        sh1_1 = s1_n_30;
                        float u0_47 = fmaxf(sv[60], 1.2582912e+07f);
                        float u1_47 = fmaxf(sv[61], 1.2582912e+07f);
                        float u2_47 = fmaxf(sv[62], 1.2582912e+07f);
                        float u3_47 = fmaxf(sv[63], 1.2582912e+07f);
                        uint32_t lo_47;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_47) : "r"(__as_u32(u0_47)), "r"(__as_u32(u1_47)));
                        uint32_t hi_47;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_47) : "r"(__as_u32(u2_47)), "r"(__as_u32(u3_47)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_158;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_158) : "r"(lo_47));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_159;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_159) : "r"(hi_47));
                        uint32_t _mov_b32_pack_u16x2_157;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_157) : "h"(_cvt_satfinite_e4m3x2_f16x2_158), "h"(_cvt_satfinite_e4m3x2_f16x2_159));
                        pw_1[15] = _mov_b32_pack_u16x2_157;
                        uint32_t s0_n_31;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_31) : "r"(sh0_1), "r"(lo_47));
                        sh0_1 = s0_n_31;
                        uint32_t s1_n_31;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_31) : "r"(sh1_1), "r"(hi_47));
                        sh1_1 = s1_n_31;
                        float u0_48 = fmaxf(sv[64], 1.2582912e+07f);
                        float u1_48 = fmaxf(sv[65], 1.2582912e+07f);
                        float u2_48 = fmaxf(sv[66], 1.2582912e+07f);
                        float u3_48 = fmaxf(sv[67], 1.2582912e+07f);
                        uint32_t lo_48;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_48) : "r"(__as_u32(u0_48)), "r"(__as_u32(u1_48)));
                        uint32_t hi_48;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_48) : "r"(__as_u32(u2_48)), "r"(__as_u32(u3_48)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_161;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_161) : "r"(lo_48));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_162;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_162) : "r"(hi_48));
                        uint32_t _mov_b32_pack_u16x2_160;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_160) : "h"(_cvt_satfinite_e4m3x2_f16x2_161), "h"(_cvt_satfinite_e4m3x2_f16x2_162));
                        pw_1[16] = _mov_b32_pack_u16x2_160;
                        uint32_t s2_n_16;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_16) : "r"(sh2_1), "r"(lo_48));
                        sh2_1 = s2_n_16;
                        uint32_t s3_n_16;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_16) : "r"(sh3_1), "r"(hi_48));
                        sh3_1 = s3_n_16;
                        float u0_49 = fmaxf(sv[68], 1.2582912e+07f);
                        float u1_49 = fmaxf(sv[69], 1.2582912e+07f);
                        float u2_49 = fmaxf(sv[70], 1.2582912e+07f);
                        float u3_49 = fmaxf(sv[71], 1.2582912e+07f);
                        uint32_t lo_49;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_49) : "r"(__as_u32(u0_49)), "r"(__as_u32(u1_49)));
                        uint32_t hi_49;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_49) : "r"(__as_u32(u2_49)), "r"(__as_u32(u3_49)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_164;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_164) : "r"(lo_49));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_165;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_165) : "r"(hi_49));
                        uint32_t _mov_b32_pack_u16x2_163;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_163) : "h"(_cvt_satfinite_e4m3x2_f16x2_164), "h"(_cvt_satfinite_e4m3x2_f16x2_165));
                        pw_1[17] = _mov_b32_pack_u16x2_163;
                        uint32_t s2_n_17;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_17) : "r"(sh2_1), "r"(lo_49));
                        sh2_1 = s2_n_17;
                        uint32_t s3_n_17;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_17) : "r"(sh3_1), "r"(hi_49));
                        sh3_1 = s3_n_17;
                        float u0_50 = fmaxf(sv[72], 1.2582912e+07f);
                        float u1_50 = fmaxf(sv[73], 1.2582912e+07f);
                        float u2_50 = fmaxf(sv[74], 1.2582912e+07f);
                        float u3_50 = fmaxf(sv[75], 1.2582912e+07f);
                        uint32_t lo_50;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_50) : "r"(__as_u32(u0_50)), "r"(__as_u32(u1_50)));
                        uint32_t hi_50;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_50) : "r"(__as_u32(u2_50)), "r"(__as_u32(u3_50)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_167;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_167) : "r"(lo_50));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_168;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_168) : "r"(hi_50));
                        uint32_t _mov_b32_pack_u16x2_166;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_166) : "h"(_cvt_satfinite_e4m3x2_f16x2_167), "h"(_cvt_satfinite_e4m3x2_f16x2_168));
                        pw_1[18] = _mov_b32_pack_u16x2_166;
                        uint32_t s2_n_18;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_18) : "r"(sh2_1), "r"(lo_50));
                        sh2_1 = s2_n_18;
                        uint32_t s3_n_18;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_18) : "r"(sh3_1), "r"(hi_50));
                        sh3_1 = s3_n_18;
                        float u0_51 = fmaxf(sv[76], 1.2582912e+07f);
                        float u1_51 = fmaxf(sv[77], 1.2582912e+07f);
                        float u2_51 = fmaxf(sv[78], 1.2582912e+07f);
                        float u3_51 = fmaxf(sv[79], 1.2582912e+07f);
                        uint32_t lo_51;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_51) : "r"(__as_u32(u0_51)), "r"(__as_u32(u1_51)));
                        uint32_t hi_51;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_51) : "r"(__as_u32(u2_51)), "r"(__as_u32(u3_51)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_170;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_170) : "r"(lo_51));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_171;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_171) : "r"(hi_51));
                        uint32_t _mov_b32_pack_u16x2_169;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_169) : "h"(_cvt_satfinite_e4m3x2_f16x2_170), "h"(_cvt_satfinite_e4m3x2_f16x2_171));
                        pw_1[19] = _mov_b32_pack_u16x2_169;
                        uint32_t s2_n_19;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_19) : "r"(sh2_1), "r"(lo_51));
                        sh2_1 = s2_n_19;
                        uint32_t s3_n_19;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_19) : "r"(sh3_1), "r"(hi_51));
                        sh3_1 = s3_n_19;
                        float u0_52 = fmaxf(sv[80], 1.2582912e+07f);
                        float u1_52 = fmaxf(sv[81], 1.2582912e+07f);
                        float u2_52 = fmaxf(sv[82], 1.2582912e+07f);
                        float u3_52 = fmaxf(sv[83], 1.2582912e+07f);
                        uint32_t lo_52;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_52) : "r"(__as_u32(u0_52)), "r"(__as_u32(u1_52)));
                        uint32_t hi_52;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_52) : "r"(__as_u32(u2_52)), "r"(__as_u32(u3_52)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_173;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_173) : "r"(lo_52));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_174;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_174) : "r"(hi_52));
                        uint32_t _mov_b32_pack_u16x2_172;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_172) : "h"(_cvt_satfinite_e4m3x2_f16x2_173), "h"(_cvt_satfinite_e4m3x2_f16x2_174));
                        pw_1[20] = _mov_b32_pack_u16x2_172;
                        uint32_t s2_n_20;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_20) : "r"(sh2_1), "r"(lo_52));
                        sh2_1 = s2_n_20;
                        uint32_t s3_n_20;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_20) : "r"(sh3_1), "r"(hi_52));
                        sh3_1 = s3_n_20;
                        float u0_53 = fmaxf(sv[84], 1.2582912e+07f);
                        float u1_53 = fmaxf(sv[85], 1.2582912e+07f);
                        float u2_53 = fmaxf(sv[86], 1.2582912e+07f);
                        float u3_53 = fmaxf(sv[87], 1.2582912e+07f);
                        uint32_t lo_53;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_53) : "r"(__as_u32(u0_53)), "r"(__as_u32(u1_53)));
                        uint32_t hi_53;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_53) : "r"(__as_u32(u2_53)), "r"(__as_u32(u3_53)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_176;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_176) : "r"(lo_53));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_177;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_177) : "r"(hi_53));
                        uint32_t _mov_b32_pack_u16x2_175;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_175) : "h"(_cvt_satfinite_e4m3x2_f16x2_176), "h"(_cvt_satfinite_e4m3x2_f16x2_177));
                        pw_1[21] = _mov_b32_pack_u16x2_175;
                        uint32_t s2_n_21;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_21) : "r"(sh2_1), "r"(lo_53));
                        sh2_1 = s2_n_21;
                        uint32_t s3_n_21;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_21) : "r"(sh3_1), "r"(hi_53));
                        sh3_1 = s3_n_21;
                        float u0_54 = fmaxf(sv[88], 1.2582912e+07f);
                        float u1_54 = fmaxf(sv[89], 1.2582912e+07f);
                        float u2_54 = fmaxf(sv[90], 1.2582912e+07f);
                        float u3_54 = fmaxf(sv[91], 1.2582912e+07f);
                        uint32_t lo_54;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_54) : "r"(__as_u32(u0_54)), "r"(__as_u32(u1_54)));
                        uint32_t hi_54;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_54) : "r"(__as_u32(u2_54)), "r"(__as_u32(u3_54)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_179;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_179) : "r"(lo_54));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_180;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_180) : "r"(hi_54));
                        uint32_t _mov_b32_pack_u16x2_178;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_178) : "h"(_cvt_satfinite_e4m3x2_f16x2_179), "h"(_cvt_satfinite_e4m3x2_f16x2_180));
                        pw_1[22] = _mov_b32_pack_u16x2_178;
                        uint32_t s2_n_22;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_22) : "r"(sh2_1), "r"(lo_54));
                        sh2_1 = s2_n_22;
                        uint32_t s3_n_22;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_22) : "r"(sh3_1), "r"(hi_54));
                        sh3_1 = s3_n_22;
                        float u0_55 = fmaxf(sv[92], 1.2582912e+07f);
                        float u1_55 = fmaxf(sv[93], 1.2582912e+07f);
                        float u2_55 = fmaxf(sv[94], 1.2582912e+07f);
                        float u3_55 = fmaxf(sv[95], 1.2582912e+07f);
                        uint32_t lo_55;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_55) : "r"(__as_u32(u0_55)), "r"(__as_u32(u1_55)));
                        uint32_t hi_55;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_55) : "r"(__as_u32(u2_55)), "r"(__as_u32(u3_55)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_182;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_182) : "r"(lo_55));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_183;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_183) : "r"(hi_55));
                        uint32_t _mov_b32_pack_u16x2_181;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_181) : "h"(_cvt_satfinite_e4m3x2_f16x2_182), "h"(_cvt_satfinite_e4m3x2_f16x2_183));
                        pw_1[23] = _mov_b32_pack_u16x2_181;
                        uint32_t s2_n_23;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_23) : "r"(sh2_1), "r"(lo_55));
                        sh2_1 = s2_n_23;
                        uint32_t s3_n_23;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_23) : "r"(sh3_1), "r"(hi_55));
                        sh3_1 = s3_n_23;
                        float u0_56 = fmaxf(sv[96], 1.2582912e+07f);
                        float u1_56 = fmaxf(sv[97], 1.2582912e+07f);
                        float u2_56 = fmaxf(sv[98], 1.2582912e+07f);
                        float u3_56 = fmaxf(sv[99], 1.2582912e+07f);
                        uint32_t lo_56;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_56) : "r"(__as_u32(u0_56)), "r"(__as_u32(u1_56)));
                        uint32_t hi_56;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_56) : "r"(__as_u32(u2_56)), "r"(__as_u32(u3_56)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_185;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_185) : "r"(lo_56));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_186;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_186) : "r"(hi_56));
                        uint32_t _mov_b32_pack_u16x2_184;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_184) : "h"(_cvt_satfinite_e4m3x2_f16x2_185), "h"(_cvt_satfinite_e4m3x2_f16x2_186));
                        pw_1[24] = _mov_b32_pack_u16x2_184;
                        uint32_t s2_n_24;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_24) : "r"(sh2_1), "r"(lo_56));
                        sh2_1 = s2_n_24;
                        uint32_t s3_n_24;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_24) : "r"(sh3_1), "r"(hi_56));
                        sh3_1 = s3_n_24;
                        float u0_57 = fmaxf(sv[100], 1.2582912e+07f);
                        float u1_57 = fmaxf(sv[101], 1.2582912e+07f);
                        float u2_57 = fmaxf(sv[102], 1.2582912e+07f);
                        float u3_57 = fmaxf(sv[103], 1.2582912e+07f);
                        uint32_t lo_57;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_57) : "r"(__as_u32(u0_57)), "r"(__as_u32(u1_57)));
                        uint32_t hi_57;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_57) : "r"(__as_u32(u2_57)), "r"(__as_u32(u3_57)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_188;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_188) : "r"(lo_57));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_189;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_189) : "r"(hi_57));
                        uint32_t _mov_b32_pack_u16x2_187;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_187) : "h"(_cvt_satfinite_e4m3x2_f16x2_188), "h"(_cvt_satfinite_e4m3x2_f16x2_189));
                        pw_1[25] = _mov_b32_pack_u16x2_187;
                        uint32_t s2_n_25;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_25) : "r"(sh2_1), "r"(lo_57));
                        sh2_1 = s2_n_25;
                        uint32_t s3_n_25;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_25) : "r"(sh3_1), "r"(hi_57));
                        sh3_1 = s3_n_25;
                        float u0_58 = fmaxf(sv[104], 1.2582912e+07f);
                        float u1_58 = fmaxf(sv[105], 1.2582912e+07f);
                        float u2_58 = fmaxf(sv[106], 1.2582912e+07f);
                        float u3_58 = fmaxf(sv[107], 1.2582912e+07f);
                        uint32_t lo_58;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_58) : "r"(__as_u32(u0_58)), "r"(__as_u32(u1_58)));
                        uint32_t hi_58;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_58) : "r"(__as_u32(u2_58)), "r"(__as_u32(u3_58)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_191;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_191) : "r"(lo_58));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_192;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_192) : "r"(hi_58));
                        uint32_t _mov_b32_pack_u16x2_190;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_190) : "h"(_cvt_satfinite_e4m3x2_f16x2_191), "h"(_cvt_satfinite_e4m3x2_f16x2_192));
                        pw_1[26] = _mov_b32_pack_u16x2_190;
                        uint32_t s2_n_26;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_26) : "r"(sh2_1), "r"(lo_58));
                        sh2_1 = s2_n_26;
                        uint32_t s3_n_26;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_26) : "r"(sh3_1), "r"(hi_58));
                        sh3_1 = s3_n_26;
                        float u0_59 = fmaxf(sv[108], 1.2582912e+07f);
                        float u1_59 = fmaxf(sv[109], 1.2582912e+07f);
                        float u2_59 = fmaxf(sv[110], 1.2582912e+07f);
                        float u3_59 = fmaxf(sv[111], 1.2582912e+07f);
                        uint32_t lo_59;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_59) : "r"(__as_u32(u0_59)), "r"(__as_u32(u1_59)));
                        uint32_t hi_59;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_59) : "r"(__as_u32(u2_59)), "r"(__as_u32(u3_59)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_194;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_194) : "r"(lo_59));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_195;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_195) : "r"(hi_59));
                        uint32_t _mov_b32_pack_u16x2_193;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_193) : "h"(_cvt_satfinite_e4m3x2_f16x2_194), "h"(_cvt_satfinite_e4m3x2_f16x2_195));
                        pw_1[27] = _mov_b32_pack_u16x2_193;
                        uint32_t s2_n_27;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_27) : "r"(sh2_1), "r"(lo_59));
                        sh2_1 = s2_n_27;
                        uint32_t s3_n_27;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_27) : "r"(sh3_1), "r"(hi_59));
                        sh3_1 = s3_n_27;
                        float u0_60 = fmaxf(sv[112], 1.2582912e+07f);
                        float u1_60 = fmaxf(sv[113], 1.2582912e+07f);
                        float u2_60 = fmaxf(sv[114], 1.2582912e+07f);
                        float u3_60 = fmaxf(sv[115], 1.2582912e+07f);
                        uint32_t lo_60;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_60) : "r"(__as_u32(u0_60)), "r"(__as_u32(u1_60)));
                        uint32_t hi_60;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_60) : "r"(__as_u32(u2_60)), "r"(__as_u32(u3_60)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_197;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_197) : "r"(lo_60));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_198;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_198) : "r"(hi_60));
                        uint32_t _mov_b32_pack_u16x2_196;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_196) : "h"(_cvt_satfinite_e4m3x2_f16x2_197), "h"(_cvt_satfinite_e4m3x2_f16x2_198));
                        pw_1[28] = _mov_b32_pack_u16x2_196;
                        uint32_t s2_n_28;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_28) : "r"(sh2_1), "r"(lo_60));
                        sh2_1 = s2_n_28;
                        uint32_t s3_n_28;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_28) : "r"(sh3_1), "r"(hi_60));
                        sh3_1 = s3_n_28;
                        float u0_61 = fmaxf(sv[116], 1.2582912e+07f);
                        float u1_61 = fmaxf(sv[117], 1.2582912e+07f);
                        float u2_61 = fmaxf(sv[118], 1.2582912e+07f);
                        float u3_61 = fmaxf(sv[119], 1.2582912e+07f);
                        uint32_t lo_61;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_61) : "r"(__as_u32(u0_61)), "r"(__as_u32(u1_61)));
                        uint32_t hi_61;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_61) : "r"(__as_u32(u2_61)), "r"(__as_u32(u3_61)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_200;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_200) : "r"(lo_61));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_201;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_201) : "r"(hi_61));
                        uint32_t _mov_b32_pack_u16x2_199;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_199) : "h"(_cvt_satfinite_e4m3x2_f16x2_200), "h"(_cvt_satfinite_e4m3x2_f16x2_201));
                        pw_1[29] = _mov_b32_pack_u16x2_199;
                        uint32_t s2_n_29;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_29) : "r"(sh2_1), "r"(lo_61));
                        sh2_1 = s2_n_29;
                        uint32_t s3_n_29;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_29) : "r"(sh3_1), "r"(hi_61));
                        sh3_1 = s3_n_29;
                        float u0_62 = fmaxf(sv[120], 1.2582912e+07f);
                        float u1_62 = fmaxf(sv[121], 1.2582912e+07f);
                        float u2_62 = fmaxf(sv[122], 1.2582912e+07f);
                        float u3_62 = fmaxf(sv[123], 1.2582912e+07f);
                        uint32_t lo_62;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_62) : "r"(__as_u32(u0_62)), "r"(__as_u32(u1_62)));
                        uint32_t hi_62;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_62) : "r"(__as_u32(u2_62)), "r"(__as_u32(u3_62)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_203;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_203) : "r"(lo_62));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_204;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_204) : "r"(hi_62));
                        uint32_t _mov_b32_pack_u16x2_202;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_202) : "h"(_cvt_satfinite_e4m3x2_f16x2_203), "h"(_cvt_satfinite_e4m3x2_f16x2_204));
                        pw_1[30] = _mov_b32_pack_u16x2_202;
                        uint32_t s2_n_30;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_30) : "r"(sh2_1), "r"(lo_62));
                        sh2_1 = s2_n_30;
                        uint32_t s3_n_30;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_30) : "r"(sh3_1), "r"(hi_62));
                        sh3_1 = s3_n_30;
                        float u0_63 = fmaxf(sv[124], 1.2582912e+07f);
                        float u1_63 = fmaxf(sv[125], 1.2582912e+07f);
                        float u2_63 = fmaxf(sv[126], 1.2582912e+07f);
                        float u3_63 = fmaxf(sv[127], 1.2582912e+07f);
                        uint32_t lo_63;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_63) : "r"(__as_u32(u0_63)), "r"(__as_u32(u1_63)));
                        uint32_t hi_63;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_63) : "r"(__as_u32(u2_63)), "r"(__as_u32(u3_63)));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_206;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_206) : "r"(lo_63));
                        uint16_t _cvt_satfinite_e4m3x2_f16x2_207;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_207) : "r"(hi_63));
                        uint32_t _mov_b32_pack_u16x2_205;
                        asm("mov.b32 %0, {%1, %2};" : "=r"(_mov_b32_pack_u16x2_205) : "h"(_cvt_satfinite_e4m3x2_f16x2_206), "h"(_cvt_satfinite_e4m3x2_f16x2_207));
                        pw_1[31] = _mov_b32_pack_u16x2_205;
                        uint32_t s2_n_31;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s2_n_31) : "r"(sh2_1), "r"(lo_63));
                        sh2_1 = s2_n_31;
                        uint32_t s3_n_31;
                        asm("add.f16x2 %0, %1, %2;" : "=r"(s3_n_31) : "r"(sh3_1), "r"(hi_63));
                        sh3_1 = s3_n_31;
                        float2 f_s0_1 = __half22float2(__as_f16x2(sh0_1));
                        float2 f_s1_1 = __half22float2(__as_f16x2(sh1_1));
                        float2 f_s2_1 = __half22float2(__as_f16x2(sh2_1));
                        float2 f_s3_1 = __half22float2(__as_f16x2(sh3_1));
                        float2 block_sum_1 = add_f32x2(add_f32x2(f_s0_1, f_s1_1), add_f32x2(f_s2_1, f_s3_1));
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
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(head_max)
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
                        row_sum = __fmaf_rn(row_sum, alpha_1, block_sum_1.x) + block_sum_1.y;
                        blk += 1;
                        row_max = row_max;
                        row_sum = row_sum;
                    }
                    int _parity_pv_done = (int)((unsigned int)blk % 2) ^ 1;
                    mbarrier_wait(pv_done_addr, _parity_pv_done);
                    int _parity_pv_done_1 = (int)((unsigned int)blk % 2) ^ 1;
                    mbarrier_wait(pv_done_addr + 8, _parity_pv_done_1);
                    sScale[half * 128 + row] = row_max;
                    sSum[half * 128 + row] = row_sum;
                    asm volatile("barrier.sync 2, 256;" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float a0 = sScale[row];
                    float a1 = sScale[128 + row];
                    float l0 = sSum[row];
                    float l1 = sSum[128 + row];
                    float m = fmaxf(a0, a1);
                    float _exp2_208 = approx_exp2(a0 - m);
                    float f0 = ((a0 > -CUDART_INF_F) ? _exp2_208 : 0.0f);
                    float _exp2_209 = approx_exp2(a1 - m);
                    float f1 = ((a1 > -CUDART_INF_F) ? _exp2_209 : 0.0f);
                    float total_sum = f0 * l0 + f1 * l1;
                    int has_mass = ((total_sum > 0.0f && total_sum == total_sum) ? 1 : 0);
                    float _rcp_210 = approx_rcp(total_sum);
                    float final_scale = ((has_mass == 1) ? _rcp_210 : 0.0f);
                    float g0 = f0 * final_scale;
                    float g1 = f1 * final_scale;
                    int o_base0 = taddr + (unsigned int)(256 + half * 64) + lane_off;
                    int vs_base = bh_kv * 128 + half * 64;
                    int use_tma = ((is_varlen == 0 && cta_tok0 + 128 <= s_q) ? 1 : 0);
                    if (use_tma == 1) {
                        if (warp == 0) {
                            if (elect_sync()) {
                                asm volatile("cp.async.bulk.wait_group.read 0;");
                            }
                        }
                        asm volatile("barrier.sync 2, 256;" ::: "memory");
                        int slab_addr = smem_o_addr + (unsigned int)((1) ? half * 16384 : 0);
                        int col_byte_base = ((1) ? 0 : half * 64);
                        #pragma unroll
                        for (int col = 0; col < 4; col++) {
                            alignas(8) float vs[16];
                            alignas(8) float vm[16];
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16) + 0);
                                vs[0 + 0] = _v4.x;
                                vs[0 + 1] = _v4.y;
                                vs[0 + 2] = _v4.z;
                                vs[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col * 16) + 0);
                                vm[0 + 0] = _v4.x;
                                vm[0 + 1] = _v4.y;
                                vm[0 + 2] = _v4.z;
                                vm[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16 + 4) + 0);
                                vs[4 + 0] = _v4.x;
                                vs[4 + 1] = _v4.y;
                                vs[4 + 2] = _v4.z;
                                vs[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col * 16 + 4) + 0);
                                vm[4 + 0] = _v4.x;
                                vm[4 + 1] = _v4.y;
                                vm[4 + 2] = _v4.z;
                                vm[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16 + 8) + 0);
                                vs[8 + 0] = _v4.x;
                                vs[8 + 1] = _v4.y;
                                vs[8 + 2] = _v4.z;
                                vs[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col * 16 + 8) + 0);
                                vm[8 + 0] = _v4.x;
                                vm[8 + 1] = _v4.y;
                                vm[8 + 2] = _v4.z;
                                vm[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16 + 12) + 0);
                                vs[12 + 0] = _v4.x;
                                vs[12 + 1] = _v4.y;
                                vs[12 + 2] = _v4.z;
                                vs[12 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col * 16 + 12) + 0);
                                vm[12 + 0] = _v4.x;
                                vm[12 + 1] = _v4.y;
                                vm[12 + 2] = _v4.z;
                                vm[12 + 3] = _v4.w;
                            }
                            alignas(8) float o0[16];
                            alignas(8) float o1[16];
                            tmem_ld_x16(&o0[0], o_base0 + col * 16);
                            tmem_ld_x16(&o1[0], o_base0 + (128 + col * 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            alignas(8) unsigned int packed[8];
                            float merged_0 = __fmaf_rn(o0[0], g0, o1[0] * g1);
                            o0[0] = ((has_mass == 1) ? __fmaf_rn(merged_0, vs[0], vm[0]) : 0.0f);
                            float merged_1 = __fmaf_rn(o0[1], g0, o1[1] * g1);
                            o0[1] = ((has_mass == 1) ? __fmaf_rn(merged_1, vs[1], vm[1]) : 0.0f);
                            float merged_2 = __fmaf_rn(o0[2], g0, o1[2] * g1);
                            o0[2] = ((has_mass == 1) ? __fmaf_rn(merged_2, vs[2], vm[2]) : 0.0f);
                            float merged_3 = __fmaf_rn(o0[3], g0, o1[3] * g1);
                            o0[3] = ((has_mass == 1) ? __fmaf_rn(merged_3, vs[3], vm[3]) : 0.0f);
                            float merged_4 = __fmaf_rn(o0[4], g0, o1[4] * g1);
                            o0[4] = ((has_mass == 1) ? __fmaf_rn(merged_4, vs[4], vm[4]) : 0.0f);
                            float merged_5 = __fmaf_rn(o0[5], g0, o1[5] * g1);
                            o0[5] = ((has_mass == 1) ? __fmaf_rn(merged_5, vs[5], vm[5]) : 0.0f);
                            float merged_6 = __fmaf_rn(o0[6], g0, o1[6] * g1);
                            o0[6] = ((has_mass == 1) ? __fmaf_rn(merged_6, vs[6], vm[6]) : 0.0f);
                            float merged_7 = __fmaf_rn(o0[7], g0, o1[7] * g1);
                            o0[7] = ((has_mass == 1) ? __fmaf_rn(merged_7, vs[7], vm[7]) : 0.0f);
                            float merged_8 = __fmaf_rn(o0[8], g0, o1[8] * g1);
                            o0[8] = ((has_mass == 1) ? __fmaf_rn(merged_8, vs[8], vm[8]) : 0.0f);
                            float merged_9 = __fmaf_rn(o0[9], g0, o1[9] * g1);
                            o0[9] = ((has_mass == 1) ? __fmaf_rn(merged_9, vs[9], vm[9]) : 0.0f);
                            float merged_10 = __fmaf_rn(o0[10], g0, o1[10] * g1);
                            o0[10] = ((has_mass == 1) ? __fmaf_rn(merged_10, vs[10], vm[10]) : 0.0f);
                            float merged_11 = __fmaf_rn(o0[11], g0, o1[11] * g1);
                            o0[11] = ((has_mass == 1) ? __fmaf_rn(merged_11, vs[11], vm[11]) : 0.0f);
                            float merged_12 = __fmaf_rn(o0[12], g0, o1[12] * g1);
                            o0[12] = ((has_mass == 1) ? __fmaf_rn(merged_12, vs[12], vm[12]) : 0.0f);
                            float merged_13 = __fmaf_rn(o0[13], g0, o1[13] * g1);
                            o0[13] = ((has_mass == 1) ? __fmaf_rn(merged_13, vs[13], vm[13]) : 0.0f);
                            float merged_14 = __fmaf_rn(o0[14], g0, o1[14] * g1);
                            o0[14] = ((has_mass == 1) ? __fmaf_rn(merged_14, vs[14], vm[14]) : 0.0f);
                            float merged_15 = __fmaf_rn(o0[15], g0, o1[15] * g1);
                            o0[15] = ((has_mass == 1) ? __fmaf_rn(merged_15, vs[15], vm[15]) : 0.0f);
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 0], o0[_lp*2+1 + 0]));
                                packed[_lp] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 2], o0[_lp*2+1 + 2]));
                                packed[_lp + 1] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 4], o0[_lp*2+1 + 4]));
                                packed[_lp + 2] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 6], o0[_lp*2+1 + 6]));
                                packed[_lp + 3] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 8], o0[_lp*2+1 + 8]));
                                packed[_lp + 4] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 10], o0[_lp*2+1 + 10]));
                                packed[_lp + 5] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 12], o0[_lp*2+1 + 12]));
                                packed[_lp + 6] = *(uint32_t*)&_bf2;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 1; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 14], o0[_lp*2+1 + 14]));
                                packed[_lp + 7] = *(uint32_t*)&_bf2;
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((slab_addr + (row * 128 + (col_byte_base + col * 32) ^ (row * 128 + (col_byte_base + col * 32) >> 7 & 7) << 4))), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((slab_addr + (row * 128 + (col_byte_base + col * 32 + 16) ^ (row * 128 + (col_byte_base + col * 32 + 16) >> 7 & 7) << 4))), "r"(packed[4]), "r"(packed[5]), "r"(packed[6]), "r"(packed[7]) : "memory");
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                tma_store_4d((&O), 0, cta_tok0, h_q, batch, smem_o_addr + 0);
                                tma_store_4d((&O), 64, cta_tok0, h_q, batch, smem_o_addr + 16384);
                                asm volatile("cp.async.bulk.commit_group;");
                            }
                        }
                    } else {
                        int o_row_off = ((is_varlen != 0) ? q_start * o_stride_s : batch * o_stride_b) + h_q * o_stride_h + tok * o_stride_s;
                        #pragma unroll
                        for (int col_1 = 0; col_1 < 4; col_1++) {
                            alignas(8) float vs_1[16];
                            alignas(8) float vm_1[16];
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16) + 0);
                                vs_1[0 + 0] = _v4.x;
                                vs_1[0 + 1] = _v4.y;
                                vs_1[0 + 2] = _v4.z;
                                vs_1[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col_1 * 16) + 0);
                                vm_1[0 + 0] = _v4.x;
                                vm_1[0 + 1] = _v4.y;
                                vm_1[0 + 2] = _v4.z;
                                vm_1[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16 + 4) + 0);
                                vs_1[4 + 0] = _v4.x;
                                vs_1[4 + 1] = _v4.y;
                                vs_1[4 + 2] = _v4.z;
                                vs_1[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col_1 * 16 + 4) + 0);
                                vm_1[4 + 0] = _v4.x;
                                vm_1[4 + 1] = _v4.y;
                                vm_1[4 + 2] = _v4.z;
                                vm_1[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16 + 8) + 0);
                                vs_1[8 + 0] = _v4.x;
                                vs_1[8 + 1] = _v4.y;
                                vs_1[8 + 2] = _v4.z;
                                vs_1[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col_1 * 16 + 8) + 0);
                                vm_1[8 + 0] = _v4.x;
                                vm_1[8 + 1] = _v4.y;
                                vm_1[8 + 2] = _v4.z;
                                vm_1[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16 + 12) + 0);
                                vs_1[12 + 0] = _v4.x;
                                vs_1[12 + 1] = _v4.y;
                                vs_1[12 + 2] = _v4.z;
                                vs_1[12 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vs_base + col_1 * 16 + 12) + 0);
                                vm_1[12 + 0] = _v4.x;
                                vm_1[12 + 1] = _v4.y;
                                vm_1[12 + 2] = _v4.z;
                                vm_1[12 + 3] = _v4.w;
                            }
                            alignas(8) float o0_1[16];
                            alignas(8) float o1_1[16];
                            tmem_ld_x16(&o0_1[0], o_base0 + col_1 * 16);
                            tmem_ld_x16(&o1_1[0], o_base0 + (128 + col_1 * 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            if (tok < s_q) {
                                alignas(8) unsigned int packed_1[8];
                                float merged_16 = __fmaf_rn(o0_1[0], g0, o1_1[0] * g1);
                                o0_1[0] = ((has_mass == 1) ? __fmaf_rn(merged_16, vs_1[0], vm_1[0]) : 0.0f);
                                float merged_17 = __fmaf_rn(o0_1[1], g0, o1_1[1] * g1);
                                o0_1[1] = ((has_mass == 1) ? __fmaf_rn(merged_17, vs_1[1], vm_1[1]) : 0.0f);
                                float merged_18 = __fmaf_rn(o0_1[2], g0, o1_1[2] * g1);
                                o0_1[2] = ((has_mass == 1) ? __fmaf_rn(merged_18, vs_1[2], vm_1[2]) : 0.0f);
                                float merged_19 = __fmaf_rn(o0_1[3], g0, o1_1[3] * g1);
                                o0_1[3] = ((has_mass == 1) ? __fmaf_rn(merged_19, vs_1[3], vm_1[3]) : 0.0f);
                                float merged_20 = __fmaf_rn(o0_1[4], g0, o1_1[4] * g1);
                                o0_1[4] = ((has_mass == 1) ? __fmaf_rn(merged_20, vs_1[4], vm_1[4]) : 0.0f);
                                float merged_21 = __fmaf_rn(o0_1[5], g0, o1_1[5] * g1);
                                o0_1[5] = ((has_mass == 1) ? __fmaf_rn(merged_21, vs_1[5], vm_1[5]) : 0.0f);
                                float merged_22 = __fmaf_rn(o0_1[6], g0, o1_1[6] * g1);
                                o0_1[6] = ((has_mass == 1) ? __fmaf_rn(merged_22, vs_1[6], vm_1[6]) : 0.0f);
                                float merged_23 = __fmaf_rn(o0_1[7], g0, o1_1[7] * g1);
                                o0_1[7] = ((has_mass == 1) ? __fmaf_rn(merged_23, vs_1[7], vm_1[7]) : 0.0f);
                                float merged_24 = __fmaf_rn(o0_1[8], g0, o1_1[8] * g1);
                                o0_1[8] = ((has_mass == 1) ? __fmaf_rn(merged_24, vs_1[8], vm_1[8]) : 0.0f);
                                float merged_25 = __fmaf_rn(o0_1[9], g0, o1_1[9] * g1);
                                o0_1[9] = ((has_mass == 1) ? __fmaf_rn(merged_25, vs_1[9], vm_1[9]) : 0.0f);
                                float merged_26 = __fmaf_rn(o0_1[10], g0, o1_1[10] * g1);
                                o0_1[10] = ((has_mass == 1) ? __fmaf_rn(merged_26, vs_1[10], vm_1[10]) : 0.0f);
                                float merged_27 = __fmaf_rn(o0_1[11], g0, o1_1[11] * g1);
                                o0_1[11] = ((has_mass == 1) ? __fmaf_rn(merged_27, vs_1[11], vm_1[11]) : 0.0f);
                                float merged_28 = __fmaf_rn(o0_1[12], g0, o1_1[12] * g1);
                                o0_1[12] = ((has_mass == 1) ? __fmaf_rn(merged_28, vs_1[12], vm_1[12]) : 0.0f);
                                float merged_29 = __fmaf_rn(o0_1[13], g0, o1_1[13] * g1);
                                o0_1[13] = ((has_mass == 1) ? __fmaf_rn(merged_29, vs_1[13], vm_1[13]) : 0.0f);
                                float merged_30 = __fmaf_rn(o0_1[14], g0, o1_1[14] * g1);
                                o0_1[14] = ((has_mass == 1) ? __fmaf_rn(merged_30, vs_1[14], vm_1[14]) : 0.0f);
                                float merged_31 = __fmaf_rn(o0_1[15], g0, o1_1[15] * g1);
                                o0_1[15] = ((has_mass == 1) ? __fmaf_rn(merged_31, vs_1[15], vm_1[15]) : 0.0f);
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 0], o0_1[_lp*2+1 + 0]));
                                    packed_1[_lp] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 2], o0_1[_lp*2+1 + 2]));
                                    packed_1[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 4], o0_1[_lp*2+1 + 4]));
                                    packed_1[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 6], o0_1[_lp*2+1 + 6]));
                                    packed_1[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 8], o0_1[_lp*2+1 + 8]));
                                    packed_1[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 10], o0_1[_lp*2+1 + 10]));
                                    packed_1[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 12], o0_1[_lp*2+1 + 12]));
                                    packed_1[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 14], o0_1[_lp*2+1 + 14]));
                                    packed_1[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                int o_elem = o_row_off + half * 64 + col_1 * 16;
                                reinterpret_cast<int4*>(O_ptr + o_elem)[0] = reinterpret_cast<int4*>(packed_1)[0];
                                reinterpret_cast<int4*>(O_ptr + (o_elem + 8))[0] = reinterpret_cast<int4*>(packed_1 + (4))[0];
                            }
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 2, 256;" ::: "memory");
                } else if (tok < s_q) {
                    int o_row_off_1 = ((is_varlen != 0) ? q_start * o_stride_s : batch * o_stride_b) + h_q * o_stride_h + tok * o_stride_s;
                    alignas(8) unsigned int zpack[4];
                    zpack[0] = 0;
                    zpack[1] = 0;
                    zpack[2] = 0;
                    zpack[3] = 0;
                    #pragma unroll
                    for (int col_2 = 0; col_2 < 4; col_2++) {
                        int o_elem_1 = o_row_off_1 + half * 64 + col_2 * 16;
                        reinterpret_cast<int4*>(O_ptr + o_elem_1)[0] = reinterpret_cast<int4*>(zpack)[0];
                        reinterpret_cast<int4*>(O_ptr + (o_elem_1 + 8))[0] = reinterpret_cast<int4*>(zpack)[0];
                    }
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
        asm volatile("setmaxnreg.dec.sync.aligned.u32 88;");
        { // correction_main
            int row_1 = warp % 4 * 32 + lane;
            unsigned int lane_off_1 = (unsigned int)(warp % 4 * 32 << 16);
            int blk_1 = 0;
            unsigned int work_stage_1 = 0;
            int bx_1 = blockIdx.x;
            unsigned int _phase_corr_sig_0 = 0;
            unsigned int _phase_pv_done_0 = 0;
            unsigned int _phase_corr_sig_1 = 0;
            unsigned int _phase_pv_done_1 = 0;
            unsigned int _phase_work_full_1 = 0;
            #pragma unroll 1
            while (true) {
                int cluster_work_1 = bx_1 / 2;
                int q_tiles_1 = ((seqlen_q > 0) ? (seqlen_q + 255) / 256 : 1);
                int bh_total_1 = num_work / q_tiles_1;
                int q_tile_1 = ((is_causal != 0) ? q_tiles_1 - 1 - cluster_work_1 / bh_total_1 : cluster_work_1 % q_tiles_1);
                int bh_q_1 = ((is_causal != 0) ? cluster_work_1 % bh_total_1 : cluster_work_1 / q_tiles_1);
                int batch_1 = bh_q_1 / num_q_heads;
                int h_q_1 = bh_q_1 % num_q_heads;
                int group_1 = num_q_heads / num_kv_heads;
                int bh_kv_1 = batch_1 * num_kv_heads + h_q_1 / group_1;
                int q_start_1 = ((is_varlen != 0) ? cu_seqlens_q[batch_1] : 0);
                int s_q_1 = ((is_varlen != 0) ? cu_seqlens_q[batch_1 + 1] - q_start_1 : seqlen_q);
                int s_kv_1 = ((is_varlen != 0) ? cu_seqlens_kv[batch_1 + 1] - cu_seqlens_kv[batch_1] : seqlen_kv);
                int q0_1 = q_tile_1 * 256;
                int visible_1 = s_kv_1;
                int first_visible_1 = s_kv_1;
                if (is_causal != 0) {
                    int last_q_1 = q0_1 + 256;
                    if (last_q_1 > s_q_1) {
                        last_q_1 = s_q_1;
                    }
                    visible_1 = s_kv_1 - s_q_1 + last_q_1;
                    first_visible_1 = s_kv_1 - s_q_1 + q0_1 + 1;
                    if (visible_1 > s_kv_1) {
                        visible_1 = s_kv_1;
                    }
                    if (first_visible_1 > s_kv_1) {
                        first_visible_1 = s_kv_1;
                    }
                }
                int num_blocks_1 = (visible_1 + 256 - 1) / 256;
                if (q0_1 >= s_q_1 || visible_1 <= 0) {
                    num_blocks_1 = 0;
                }
                int n_full_1 = first_visible_1 / 256;
                if (n_full_1 < 0) {
                    n_full_1 = 0;
                }
                if (n_full_1 > num_blocks_1) {
                    n_full_1 = num_blocks_1;
                }
                if (num_blocks_1 > 0) {
                    #pragma unroll 1
                    for (int n_iter_2 = 0; n_iter_2 < num_blocks_1; n_iter_2++) {
                        mbarrier_wait_hint(corr_sig_addr, _phase_corr_sig_0, 1000000);
                        _phase_corr_sig_0 ^= 1;
                        float scale = sScale[row_1];
                        if (n_iter_2 > 0) {
                            mbarrier_wait_hint(pv_done_addr, _phase_pv_done_0, 1000000);
                            _phase_pv_done_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _warp_vote_0 = __any_sync(0xFFFFFFFF, scale < 1.0f);
                            if (_warp_vote_0 != 0) {
                                #pragma unroll
                                for (int cr_col = 0; cr_col < 2; cr_col++) {
                                    int cr_addr = taddr + 256 + lane_off_1 + (unsigned int)(cr_col * 64);
                                    alignas(8) float acc[64];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.32x32b.x64.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                                        : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]), "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]), "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]), "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]), "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]), "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31]), "=f"(acc[32]), "=f"(acc[33]), "=f"(acc[34]), "=f"(acc[35]), "=f"(acc[36]), "=f"(acc[37]), "=f"(acc[38]), "=f"(acc[39]), "=f"(acc[40]), "=f"(acc[41]), "=f"(acc[42]), "=f"(acc[43]), "=f"(acc[44]), "=f"(acc[45]), "=f"(acc[46]), "=f"(acc[47]), "=f"(acc[48]), "=f"(acc[49]), "=f"(acc[50]), "=f"(acc[51]), "=f"(acc[52]), "=f"(acc[53]), "=f"(acc[54]), "=f"(acc[55]), "=f"(acc[56]), "=f"(acc[57]), "=f"(acc[58]), "=f"(acc[59]), "=f"(acc[60]), "=f"(acc[61]), "=f"(acc[62]), "=f"(acc[63])
                                        : "r"(cr_addr));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    const float2 _scale2_1 = {scale, scale};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 32; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(acc)[_ls], _scale2_1);
                                    asm volatile(
                                        "tcgen05.st.sync.aligned.32x32b.x64.b32"
                                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};"
                                        :: "r"(cr_addr), "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]), "f"(acc[8]), "f"(acc[9]), "f"(acc[10]), "f"(acc[11]), "f"(acc[12]), "f"(acc[13]), "f"(acc[14]), "f"(acc[15]), "f"(acc[16]), "f"(acc[17]), "f"(acc[18]), "f"(acc[19]), "f"(acc[20]), "f"(acc[21]), "f"(acc[22]), "f"(acc[23]), "f"(acc[24]), "f"(acc[25]), "f"(acc[26]), "f"(acc[27]), "f"(acc[28]), "f"(acc[29]), "f"(acc[30]), "f"(acc[31]), "f"(acc[32]), "f"(acc[33]), "f"(acc[34]), "f"(acc[35]), "f"(acc[36]), "f"(acc[37]), "f"(acc[38]), "f"(acc[39]), "f"(acc[40]), "f"(acc[41]), "f"(acc[42]), "f"(acc[43]), "f"(acc[44]), "f"(acc[45]), "f"(acc[46]), "f"(acc[47]), "f"(acc[48]), "f"(acc[49]), "f"(acc[50]), "f"(acc[51]), "f"(acc[52]), "f"(acc[53]), "f"(acc[54]), "f"(acc[55]), "f"(acc[56]), "f"(acc[57]), "f"(acc[58]), "f"(acc[59]), "f"(acc[60]), "f"(acc[61]), "f"(acc[62]), "f"(acc[63]));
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
                        if (n_iter_2 > 0) {
                            mbarrier_wait_hint(pv_done_addr + 8, _phase_pv_done_1, 1000000);
                            _phase_pv_done_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _warp_vote_2 = __any_sync(0xFFFFFFFF, scale_0 < 1.0f);
                            if (_warp_vote_2 != 0) {
                                #pragma unroll
                                for (int cr_col_1 = 0; cr_col_1 < 2; cr_col_1++) {
                                    int cr_addr_1 = taddr + 384 + lane_off_1 + (unsigned int)(cr_col_1 * 64);
                                    alignas(8) float acc_1[64];
                                    asm volatile(
                                        "tcgen05.ld.sync.aligned.32x32b.x64.b32"
                                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                                        : "=f"(acc_1[0]), "=f"(acc_1[1]), "=f"(acc_1[2]), "=f"(acc_1[3]), "=f"(acc_1[4]), "=f"(acc_1[5]), "=f"(acc_1[6]), "=f"(acc_1[7]), "=f"(acc_1[8]), "=f"(acc_1[9]), "=f"(acc_1[10]), "=f"(acc_1[11]), "=f"(acc_1[12]), "=f"(acc_1[13]), "=f"(acc_1[14]), "=f"(acc_1[15]), "=f"(acc_1[16]), "=f"(acc_1[17]), "=f"(acc_1[18]), "=f"(acc_1[19]), "=f"(acc_1[20]), "=f"(acc_1[21]), "=f"(acc_1[22]), "=f"(acc_1[23]), "=f"(acc_1[24]), "=f"(acc_1[25]), "=f"(acc_1[26]), "=f"(acc_1[27]), "=f"(acc_1[28]), "=f"(acc_1[29]), "=f"(acc_1[30]), "=f"(acc_1[31]), "=f"(acc_1[32]), "=f"(acc_1[33]), "=f"(acc_1[34]), "=f"(acc_1[35]), "=f"(acc_1[36]), "=f"(acc_1[37]), "=f"(acc_1[38]), "=f"(acc_1[39]), "=f"(acc_1[40]), "=f"(acc_1[41]), "=f"(acc_1[42]), "=f"(acc_1[43]), "=f"(acc_1[44]), "=f"(acc_1[45]), "=f"(acc_1[46]), "=f"(acc_1[47]), "=f"(acc_1[48]), "=f"(acc_1[49]), "=f"(acc_1[50]), "=f"(acc_1[51]), "=f"(acc_1[52]), "=f"(acc_1[53]), "=f"(acc_1[54]), "=f"(acc_1[55]), "=f"(acc_1[56]), "=f"(acc_1[57]), "=f"(acc_1[58]), "=f"(acc_1[59]), "=f"(acc_1[60]), "=f"(acc_1[61]), "=f"(acc_1[62]), "=f"(acc_1[63])
                                        : "r"(cr_addr_1));
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    const float2 _scale2_3 = {scale_0, scale_0};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 32; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(acc_1)[_ls], _scale2_3);
                                    asm volatile(
                                        "tcgen05.st.sync.aligned.32x32b.x64.b32"
                                        " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};"
                                        :: "r"(cr_addr_1), "f"(acc_1[0]), "f"(acc_1[1]), "f"(acc_1[2]), "f"(acc_1[3]), "f"(acc_1[4]), "f"(acc_1[5]), "f"(acc_1[6]), "f"(acc_1[7]), "f"(acc_1[8]), "f"(acc_1[9]), "f"(acc_1[10]), "f"(acc_1[11]), "f"(acc_1[12]), "f"(acc_1[13]), "f"(acc_1[14]), "f"(acc_1[15]), "f"(acc_1[16]), "f"(acc_1[17]), "f"(acc_1[18]), "f"(acc_1[19]), "f"(acc_1[20]), "f"(acc_1[21]), "f"(acc_1[22]), "f"(acc_1[23]), "f"(acc_1[24]), "f"(acc_1[25]), "f"(acc_1[26]), "f"(acc_1[27]), "f"(acc_1[28]), "f"(acc_1[29]), "f"(acc_1[30]), "f"(acc_1[31]), "f"(acc_1[32]), "f"(acc_1[33]), "f"(acc_1[34]), "f"(acc_1[35]), "f"(acc_1[36]), "f"(acc_1[37]), "f"(acc_1[38]), "f"(acc_1[39]), "f"(acc_1[40]), "f"(acc_1[41]), "f"(acc_1[42]), "f"(acc_1[43]), "f"(acc_1[44]), "f"(acc_1[45]), "f"(acc_1[46]), "f"(acc_1[47]), "f"(acc_1[48]), "f"(acc_1[49]), "f"(acc_1[50]), "f"(acc_1[51]), "f"(acc_1[52]), "f"(acc_1[53]), "f"(acc_1[54]), "f"(acc_1[55]), "f"(acc_1[56]), "f"(acc_1[57]), "f"(acc_1[58]), "f"(acc_1[59]), "f"(acc_1[60]), "f"(acc_1[61]), "f"(acc_1[62]), "f"(acc_1[63]));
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
                int qk_gen = 0;
                int pv_gen = 0;
                #pragma unroll 1
                while (true) {
                    int cluster_work_2 = bx_2 / 2;
                    int q_tiles_2 = ((seqlen_q > 0) ? (seqlen_q + 255) / 256 : 1);
                    int bh_total_2 = num_work / q_tiles_2;
                    int q_tile_2 = ((is_causal != 0) ? q_tiles_2 - 1 - cluster_work_2 / bh_total_2 : cluster_work_2 % q_tiles_2);
                    int bh_q_2 = ((is_causal != 0) ? cluster_work_2 % bh_total_2 : cluster_work_2 / q_tiles_2);
                    int batch_2 = bh_q_2 / num_q_heads;
                    int h_q_2 = bh_q_2 % num_q_heads;
                    int group_2 = num_q_heads / num_kv_heads;
                    int bh_kv_2 = batch_2 * num_kv_heads + h_q_2 / group_2;
                    int q_start_2 = ((is_varlen != 0) ? cu_seqlens_q[batch_2] : 0);
                    int s_q_2 = ((is_varlen != 0) ? cu_seqlens_q[batch_2 + 1] - q_start_2 : seqlen_q);
                    int s_kv_2 = ((is_varlen != 0) ? cu_seqlens_kv[batch_2 + 1] - cu_seqlens_kv[batch_2] : seqlen_kv);
                    int q0_2 = q_tile_2 * 256;
                    int visible_2 = s_kv_2;
                    int first_visible_2 = s_kv_2;
                    if (is_causal != 0) {
                        int last_q_2 = q0_2 + 256;
                        if (last_q_2 > s_q_2) {
                            last_q_2 = s_q_2;
                        }
                        visible_2 = s_kv_2 - s_q_2 + last_q_2;
                        first_visible_2 = s_kv_2 - s_q_2 + q0_2 + 1;
                        if (visible_2 > s_kv_2) {
                            visible_2 = s_kv_2;
                        }
                        if (first_visible_2 > s_kv_2) {
                            first_visible_2 = s_kv_2;
                        }
                    }
                    int num_blocks_2 = (visible_2 + 256 - 1) / 256;
                    if (q0_2 >= s_q_2 || visible_2 <= 0) {
                        num_blocks_2 = 0;
                    }
                    int n_full_2 = first_visible_2 / 256;
                    if (n_full_2 < 0) {
                        n_full_2 = 0;
                    }
                    if (n_full_2 > num_blocks_2) {
                        n_full_2 = num_blocks_2;
                    }
                    if (num_blocks_2 > 0) {
                        mbarrier_wait_cluster_hint(q_full_addr + (q_stage) * 8, _phase_q_full, 10000000);
                        int lead = ((num_blocks_2 > 1) ? 2 : 1);
                        #pragma unroll 1
                        for (int lead_iter = 0; lead_iter < lead; lead_iter++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_hint(s_empty_addr, _phase_s_empty_0, 1000000);
                            _phase_s_empty_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage) * 1536);
                            int b_lo = make_warp_uniform((((smem_k0_addr) >> 4) & 0x3FFF) + (k_stage) * 2560);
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
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(a_lo), "r"(b_lo), "r"(tmem_scores_0), "r"(0) : "memory");
                            int ac_lo = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage) * 1536);
                            int bc_lo = make_warp_uniform((((smem_kc0_addr) >> 4) & 0x3FFF) + (k_stage) * 2560);
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x80004020;\n\t"
                    "mov.b32 bdhi, 0x80004020;\n\t"
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(ac_lo), "r"(bc_lo), "r"(tmem_scores_0), "r"(1) : "memory");
                            elect_commit_cg2_multicast(s_full_addr, (uint16_t)(3));
                            qk_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 3) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                        #pragma unroll 1
                        for (int n_iter_3 = 0; n_iter_3 < num_blocks_2 - 2; n_iter_3++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_hint(p_full_addr, _phase_p_full_0, 1000000);
                            _phase_p_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_1 = ((((smem_v0_addr) >> 4) & 0x3FFF) | 0x2000000) + (k_stage) * 2560;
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
                    "mov.b32 id, 270598160;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(b_lo_1), "r"(tmem_probs_0), "r"(((n_iter_3 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr, (uint16_t)(3));
                            mbarrier_wait_hint(s_empty_addr, _phase_s_empty_0, 1000000);
                            _phase_s_empty_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_1 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage) * 1536);
                            int b_lo_0 = make_warp_uniform((((smem_k0_addr) >> 4) & 0x3FFF) + (k_stage) * 2560);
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
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(a_lo_1), "r"(b_lo_0), "r"(tmem_scores_0), "r"(0) : "memory");
                            int ac_lo_1 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage) * 1536);
                            int bc_lo_1 = make_warp_uniform((((smem_kc0_addr) >> 4) & 0x3FFF) + (k_stage) * 2560);
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x80004020;\n\t"
                    "mov.b32 bdhi, 0x80004020;\n\t"
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(ac_lo_1), "r"(bc_lo_1), "r"(tmem_scores_0), "r"(1) : "memory");
                            elect_commit_cg2_multicast(s_full_addr, (uint16_t)(3));
                            qk_gen += 1;
                            pv_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 3) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                        elect_commit_cg2_multicast(q_empty_addr + (q_stage) * 8, (uint16_t)(3));
                        q_stage += 1;
                        if (q_stage == 2) { q_stage = 0; _phase_q_full ^= 1; }
                        #pragma unroll 1
                        for (int tail_iter = 0; tail_iter < lead; tail_iter++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_hint(p_full_addr, _phase_p_full_0, 1000000);
                            _phase_p_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_2 = ((((smem_v0_addr) >> 4) & 0x3FFF) | 0x2000000) + (k_stage) * 2560;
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
                    "mov.b32 id, 270598160;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(b_lo_2), "r"(tmem_probs_0), "r"(((((num_blocks_2 - lead + tail_iter == 0) ? 1 : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr, (uint16_t)(3));
                            pv_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 3) { k_stage = 0; _phase_kv_full ^= 1; }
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
                }
            }
        }
    }
    // ---- Role: load ----
    if (warp == 13) {
        { // load_main
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            unsigned int q_stage_1 = 0;
            unsigned int load_stage = 0;
            unsigned int work_stage_3 = 0;
            int bx_3 = blockIdx.x;
            unsigned int _phase_q_empty = 1;
            unsigned int _phase_kv_empty = 1;
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_work_full_3 = 0;
            #pragma unroll 1
            while (true) {
                int cluster_work_3 = bx_3 / 2;
                int q_tiles_3 = ((seqlen_q > 0) ? (seqlen_q + 255) / 256 : 1);
                int bh_total_3 = num_work / q_tiles_3;
                int q_tile_3 = ((is_causal != 0) ? q_tiles_3 - 1 - cluster_work_3 / bh_total_3 : cluster_work_3 % q_tiles_3);
                int bh_q_3 = ((is_causal != 0) ? cluster_work_3 % bh_total_3 : cluster_work_3 / q_tiles_3);
                int batch_3 = bh_q_3 / num_q_heads;
                int h_q_3 = bh_q_3 % num_q_heads;
                int group_3 = num_q_heads / num_kv_heads;
                int bh_kv_3 = batch_3 * num_kv_heads + h_q_3 / group_3;
                int q_start_3 = ((is_varlen != 0) ? cu_seqlens_q[batch_3] : 0);
                int s_q_3 = ((is_varlen != 0) ? cu_seqlens_q[batch_3 + 1] - q_start_3 : seqlen_q);
                int s_kv_3 = ((is_varlen != 0) ? cu_seqlens_kv[batch_3 + 1] - cu_seqlens_kv[batch_3] : seqlen_kv);
                int q0_3 = q_tile_3 * 256;
                int visible_3 = s_kv_3;
                int first_visible_3 = s_kv_3;
                if (is_causal != 0) {
                    int last_q_3 = q0_3 + 256;
                    if (last_q_3 > s_q_3) {
                        last_q_3 = s_q_3;
                    }
                    visible_3 = s_kv_3 - s_q_3 + last_q_3;
                    first_visible_3 = s_kv_3 - s_q_3 + q0_3 + 1;
                    if (visible_3 > s_kv_3) {
                        visible_3 = s_kv_3;
                    }
                    if (first_visible_3 > s_kv_3) {
                        first_visible_3 = s_kv_3;
                    }
                }
                int num_blocks_3 = (visible_3 + 256 - 1) / 256;
                if (q0_3 >= s_q_3 || visible_3 <= 0) {
                    num_blocks_3 = 0;
                }
                int n_full_3 = first_visible_3 / 256;
                if (n_full_3 < 0) {
                    n_full_3 = 0;
                }
                if (n_full_3 > num_blocks_3) {
                    n_full_3 = num_blocks_3;
                }
                if (num_blocks_3 > 0) {
                    mbarrier_wait(q_empty_addr + (q_stage_1) * 8, _phase_q_empty);
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(24576)) : "memory");
                        int q_row_cta = q0_3 + cta_rank * 128;
                        tma_3d_gmem2smem_cta2(smem_q_addr + q_stage_1 * 24576, (&Q8), 0, q_row_cta, bh_q_3, ((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_qc_addr + q_stage_1 * 24576, (&QC8), 0, q_row_cta, bh_q_3, ((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF));
                    }
                    q_stage_1 += 1;
                    if (q_stage_1 == 2) { q_stage_1 = 0; _phase_q_empty ^= 1; }
                    int lag = ((num_blocks_3 > 1) ? 2 : 1);
                    int k_tx_bytes = 24576;
                    int v_tx_bytes = 16384;
                    #pragma unroll 1
                    for (int s = 0; s < num_blocks_3 + lag; s++) {
                        mbarrier_wait_hint(kv_empty_addr + (load_stage) * 8, _phase_kv_empty, 1000000);
                        if (elect_sync()) {
                            int nbytes = ((s < num_blocks_3) ? k_tx_bytes : 0) + ((s >= lag) ? v_tx_bytes : 0);
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(nbytes)) : "memory");
                            if (s < num_blocks_3) {
                                int k_row_cta_0 = s * 256 + cta_rank * 64;
                                tma_3d_gmem2smem_cta2(smem_k0_addr + load_stage * 40960, (&K8), 0, k_row_cta_0, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_kc0_addr + load_stage * 40960, (&KC8), 0, k_row_cta_0, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                int k_row_cta_1 = s * 256 + 128 + cta_rank * 64;
                                tma_3d_gmem2smem_cta2(smem_k1_addr + load_stage * 40960, (&K8), 0, k_row_cta_1, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_kc1_addr + load_stage * 40960, (&KC8), 0, k_row_cta_1, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                            }
                            if (s >= lag) {
                                int v_row_0 = (s - lag) * 256;
                                tma_3d_gmem2smem_cta2(smem_v0_addr + load_stage * 40960, (&V8), cta_rank * 64, v_row_0, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                int v_row_1 = (s - lag) * 256 + 128;
                                tma_3d_gmem2smem_cta2(smem_v1_addr + load_stage * 40960, (&V8), cta_rank * 64, v_row_1, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                            }
                        }
                        load_stage += 1;
                        if (load_stage == 3) { load_stage = 0; _phase_kv_empty ^= 1; }
                    }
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
            }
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
                int qk_gen_1 = 0;
                int pv_gen_1 = 0;
                #pragma unroll 1
                while (true) {
                    int cluster_work_4 = bx_4 / 2;
                    int q_tiles_4 = ((seqlen_q > 0) ? (seqlen_q + 255) / 256 : 1);
                    int bh_total_4 = num_work / q_tiles_4;
                    int q_tile_4 = ((is_causal != 0) ? q_tiles_4 - 1 - cluster_work_4 / bh_total_4 : cluster_work_4 % q_tiles_4);
                    int bh_q_4 = ((is_causal != 0) ? cluster_work_4 % bh_total_4 : cluster_work_4 / q_tiles_4);
                    int batch_4 = bh_q_4 / num_q_heads;
                    int h_q_4 = bh_q_4 % num_q_heads;
                    int group_4 = num_q_heads / num_kv_heads;
                    int bh_kv_4 = batch_4 * num_kv_heads + h_q_4 / group_4;
                    int q_start_4 = ((is_varlen != 0) ? cu_seqlens_q[batch_4] : 0);
                    int s_q_4 = ((is_varlen != 0) ? cu_seqlens_q[batch_4 + 1] - q_start_4 : seqlen_q);
                    int s_kv_4 = ((is_varlen != 0) ? cu_seqlens_kv[batch_4 + 1] - cu_seqlens_kv[batch_4] : seqlen_kv);
                    int q0_4 = q_tile_4 * 256;
                    int visible_4 = s_kv_4;
                    int first_visible_4 = s_kv_4;
                    if (is_causal != 0) {
                        int last_q_4 = q0_4 + 256;
                        if (last_q_4 > s_q_4) {
                            last_q_4 = s_q_4;
                        }
                        visible_4 = s_kv_4 - s_q_4 + last_q_4;
                        first_visible_4 = s_kv_4 - s_q_4 + q0_4 + 1;
                        if (visible_4 > s_kv_4) {
                            visible_4 = s_kv_4;
                        }
                        if (first_visible_4 > s_kv_4) {
                            first_visible_4 = s_kv_4;
                        }
                    }
                    int num_blocks_4 = (visible_4 + 256 - 1) / 256;
                    if (q0_4 >= s_q_4 || visible_4 <= 0) {
                        num_blocks_4 = 0;
                    }
                    int n_full_4 = first_visible_4 / 256;
                    if (n_full_4 < 0) {
                        n_full_4 = 0;
                    }
                    if (n_full_4 > num_blocks_4) {
                        n_full_4 = num_blocks_4;
                    }
                    if (num_blocks_4 > 0) {
                        mbarrier_wait_cluster_hint(q_full_addr + (q_stage_2) * 8, _phase_q_full_1, 10000000);
                        int lead_1 = ((num_blocks_4 > 1) ? 2 : 1);
                        #pragma unroll 1
                        for (int lead_iter_1 = 0; lead_iter_1 < lead_1; lead_iter_1++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_hint(s_empty_addr + 8, _phase_s_empty_1, 1000000);
                            _phase_s_empty_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_2 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1536);
                            int b_lo_3 = make_warp_uniform((((smem_k1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 2560);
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
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(a_lo_2), "r"(b_lo_3), "r"(tmem_scores_1), "r"(0) : "memory");
                            int ac_lo_2 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1536);
                            int bc_lo_2 = make_warp_uniform((((smem_kc1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 2560);
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x80004020;\n\t"
                    "mov.b32 bdhi, 0x80004020;\n\t"
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(ac_lo_2), "r"(bc_lo_2), "r"(tmem_scores_1), "r"(1) : "memory");
                            elect_commit_cg2_multicast(s_full_addr + 8, (uint16_t)(3));
                            qk_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 3) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                        #pragma unroll 1
                        for (int n_iter_4 = 0; n_iter_4 < num_blocks_4 - 2; n_iter_4++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_hint(p_full_addr + 8, _phase_p_full_1, 1000000);
                            _phase_p_full_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_4 = ((((smem_v1_addr) >> 4) & 0x3FFF) | 0x2000000) + (k_stage_1) * 2560;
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
                    "mov.b32 id, 270598160;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(b_lo_4), "r"(tmem_probs_1), "r"(((n_iter_4 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr + 8, (uint16_t)(3));
                            mbarrier_wait_hint(s_empty_addr + 8, _phase_s_empty_1, 1000000);
                            _phase_s_empty_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_3 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1536);
                            int b_lo_1_1 = make_warp_uniform((((smem_k1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 2560);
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
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(a_lo_3), "r"(b_lo_1_1), "r"(tmem_scores_1), "r"(0) : "memory");
                            int ac_lo_3 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1536);
                            int bc_lo_3 = make_warp_uniform((((smem_kc1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 2560);
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 adhi, 0x80004020;\n\t"
                    "mov.b32 bdhi, 0x80004020;\n\t"
                    "mov.b32 id, 270532624;\n\t"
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
                    :: "r"(ac_lo_3), "r"(bc_lo_3), "r"(tmem_scores_1), "r"(1) : "memory");
                            elect_commit_cg2_multicast(s_full_addr + 8, (uint16_t)(3));
                            qk_gen_1 += 1;
                            pv_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 3) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                        elect_commit_cg2_multicast(q_empty_addr + (q_stage_2) * 8, (uint16_t)(3));
                        q_stage_2 += 1;
                        if (q_stage_2 == 2) { q_stage_2 = 0; _phase_q_full_1 ^= 1; }
                        #pragma unroll 1
                        for (int tail_iter_1 = 0; tail_iter_1 < lead_1; tail_iter_1++) {
                            mbarrier_wait_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_hint(p_full_addr + 8, _phase_p_full_1, 1000000);
                            _phase_p_full_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_5 = ((((smem_v1_addr) >> 4) & 0x3FFF) | 0x2000000) + (k_stage_1) * 2560;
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
                    "mov.b32 id, 270598160;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(b_lo_5), "r"(tmem_probs_1), "r"(((((num_blocks_4 - lead_1 + tail_iter_1 == 0) ? 1 : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr + 8, (uint16_t)(3));
                            pv_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 3) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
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
                }
            }
        }
    }
    // ---- Role: idle ----
    if (warp == 15) {
        // idle — no tasks assigned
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
