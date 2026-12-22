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

// Only the correction handshake stays within a CTA. Other barriers receive
// peer arrivals or multicast completions, even when polled via a local address.
__device__ __forceinline__ void mbarrier_wait_cluster(int mbar_addr, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64"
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

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    float2 r;
    asm("add.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 mul_f32x2_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
}


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)

__device__ __forceinline__ float2 fma_f32x2_rn_noftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b),
          "l"(*(const unsigned long long*)&c));
    return r;
}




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
kernel_cake_deco_fp8_attention_813a9608dd7a3edff703(const __grid_constant__ CUtensorMap Q8, const __grid_constant__ CUtensorMap QC8, const __grid_constant__ CUtensorMap K8, const __grid_constant__ CUtensorMap KC8, const __grid_constant__ CUtensorMap V8, const __grid_constant__ CUtensorMap O, __nv_bfloat16* __restrict__ O_ptr, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_scale, float* __restrict__ v_mean_head, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int num_work, int is_causal, int is_varlen, int o_stride_b, int o_stride_s, int o_stride_h, float softmax_scale_log2)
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
    #define kv_empty_addr (mbar_base + 72)
    #define s_full_addr (mbar_base + 112)
    #define s_empty_addr (mbar_base + 128)
    #define p_full_addr (mbar_base + 144)
    #define pv_done_addr (mbar_base + 160)
    #define corr_sig_addr (mbar_base + 176)
    #define corr_done_addr (mbar_base + 192)
    #define work_full_addr (mbar_base + 208)
    #define work_empty_addr (mbar_base + 224)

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
    float* sInvVs = reinterpret_cast<float*>(smem_raw + 1088);
    const int sInvVs_addr = smem + 1088;
    float* sVm0 = reinterpret_cast<float*>(smem_raw + 1600);
    const int sVm0_addr = smem + 1600;
    float* sVm1 = reinterpret_cast<float*>(smem_raw + 2112);
    const int sVm1_addr = smem + 2112;
    float* sScale = reinterpret_cast<float*>(smem_raw + 2624);
    const int sScale_addr = smem + 2624;
    float* sSum = reinterpret_cast<float*>(smem_raw + 3648);
    const int sSum_addr = smem + 3648;
    float* sLastSum = reinterpret_cast<float*>(smem_raw + 4672);
    const int sLastSum_addr = smem + 4672;
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 6144);
    const int smem_q_addr = smem + 6144;
    uint8_t* smem_qc = reinterpret_cast<uint8_t*>(smem_raw + 14336);
    const int smem_qc_addr = smem + 14336;
    __nv_bfloat16* smem_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 38912);
    const int smem_o_addr = smem + 38912;
    uint8_t* smem_k0 = reinterpret_cast<uint8_t*>(smem_raw + 55296);
    const int smem_k0_addr = smem + 55296;
    uint8_t* smem_k1 = reinterpret_cast<uint8_t*>(smem_raw + 59392);
    const int smem_k1_addr = smem + 59392;
    uint8_t* smem_v0 = reinterpret_cast<uint8_t*>(smem_raw + 63488);
    const int smem_v0_addr = smem + 63488;
    uint8_t* smem_v1 = reinterpret_cast<uint8_t*>(smem_raw + 67584);
    const int smem_v1_addr = smem + 67584;
    uint8_t* smem_kc0 = reinterpret_cast<uint8_t*>(smem_raw + 71680);
    const int smem_kc0_addr = smem + 71680;
    uint8_t* smem_kc1 = reinterpret_cast<uint8_t*>(smem_raw + 75776);
    const int smem_kc1_addr = smem + 75776;

    // Mbarrier init (30 barriers at smem_raw[0..240))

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
            // kv_full: 5 barriers, init_count=2
            mbarrier_init(smem + 32, 2);
            mbarrier_init(smem + 40, 2);
            mbarrier_init(smem + 48, 2);
            mbarrier_init(smem + 56, 2);
            mbarrier_init(smem + 64, 2);
            // kv_empty: 5 barriers, init_count=2
            mbarrier_init(smem + 72, 2);
            mbarrier_init(smem + 80, 2);
            mbarrier_init(smem + 88, 2);
            mbarrier_init(smem + 96, 2);
            mbarrier_init(smem + 104, 2);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 112, 1);
            mbarrier_init(smem + 120, 1);
            // s_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 128, 256);
            mbarrier_init(smem + 136, 256);
            // p_full: 2 barriers, init_count=512
            mbarrier_init(smem + 144, 512);
            mbarrier_init(smem + 152, 512);
            // pv_done: 2 barriers, init_count=1
            mbarrier_init(smem + 160, 1);
            mbarrier_init(smem + 168, 1);
            // corr_sig: 2 barriers, init_count=128
            mbarrier_init(smem + 176, 128);
            mbarrier_init(smem + 184, 128);
            // corr_done: 2 barriers, init_count=128
            mbarrier_init(smem + 192, 128);
            mbarrier_init(smem + 200, 128);
            // --- pipeline 'work_pipe' ---
            // work_full: 2 barriers, init_count=1
            mbarrier_init(smem + 208, 1);
            mbarrier_init(smem + 216, 1);
            // work_empty: 2 barriers, init_count=896
            mbarrier_init(smem + 224, 896);
            mbarrier_init(smem + 232, 896);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 448 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 240);
    if (warp == 0) {
        int _tmem_hold = smem + 240;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_scores_0 = taddr;
    const unsigned int tmem_scores_1 = taddr + 128;
    const unsigned int tmem_probs_0 = taddr + 384;
    const unsigned int tmem_probs_1 = taddr + 416;
    const unsigned int tmem_output_0 = taddr + 256;
    const unsigned int tmem_output_1 = taddr + 320;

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
            int p_base = taddr + (unsigned int)(384 + half * 32) + lane_off;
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
                    mbarrier_wait_cluster(s_full_addr + (half) * 8, _phase_s_full);
                    _phase_s_full ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1030
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                    #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                    #endif
#else
#endif
                    asm volatile(
#if __CUDA_ARCH__ == 1030
                        "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                        : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(head_max)
#else
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
#endif
                        : "r"(s_base));
                    #pragma unroll 1
                    for (int n_iter = 0; n_iter < n_full; n_iter++) {
                        int kb_idx = n_iter * 2 + half;
                        int kb_safe = ((kb_idx < num_kv_blocks) ? kb_idx : num_kv_blocks - 1);
                        float c_tile = cq * k_scale[kbase + kb_safe];
                        float tile_max = -CUDART_INF_F;
#if __CUDA_ARCH__ == 1030
                        float tm_1 = -CUDART_INF_F;
                        float tm_2 = -CUDART_INF_F;
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
#else
#endif
                        asm volatile(
#if __CUDA_ARCH__ == 1030
                            "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63]), "=f"(tm_1)
#else
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
#endif
                            : "r"(s_base + 32));
#if __CUDA_ARCH__ == 1030
                        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                        #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                        #endif
#else
#endif
                        asm volatile(
#if __CUDA_ARCH__ == 1030
                            "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, [%65];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95]), "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127]), "=f"(tm_2)
#else
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95])
#endif
                            : "r"(s_base + 64));
#if __CUDA_ARCH__ == 1030
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        tile_max = max_noftz(max_noftz(head_max, tm_1), tm_2);
#else
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127])
                            : "r"(s_base + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
#if __CUDA_ARCH__ == 1030
#else
                        float2 _reg_reduce_max2_1 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_1);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_1);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_1);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_1);
                        float _reg_array_reduce_0 = row_max_reduce(_reg_reduce_max2_1);
                        tile_max = _reg_array_reduce_0;
#endif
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
#if __CUDA_ARCH__ == 1030
                        float _exp2_0 = approx_exp2(log_alpha);
                        float alpha = ((log_alpha >= -0.8073549f) ? 1.0f : _exp2_0);
#else
                        float _exp2_2 = approx_exp2(log_alpha);
                        float alpha = ((log_alpha >= -0.8073549f) ? 1.0f : _exp2_2);
#endif
                        row_max = chosen;
                        sScale[half * 128 + row] = alpha;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
#if __CUDA_ARCH__ == 1030
                        const float2 _fma_b2_1 = {c1024, c1024};
                        const float2 _fma_c2_2 = {bias_m, bias_m};
#else
                        const float2 _fma_b2_3 = {c1024, c1024};
                        const float2 _fma_c2_4 = {bias_m, bias_m};
#endif
                        #pragma unroll
                        for (int _lf = 0; _lf < 64; _lf++)
#if __CUDA_ARCH__ == 1030
                            fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_1, _fma_c2_2);
#else
                            fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_3, _fma_c2_4);
#endif
                        unsigned int sh0 = 0;
                        unsigned int sh1 = 0;
                        if (n_iter > 0) {
                            int _parity_pv_done = (int)((unsigned int)blk % 2) ^ 1;
                            mbarrier_wait_cluster(pv_done_addr + (half) * 8, _parity_pv_done);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        alignas(8) unsigned int pw_h_0[16];
                        #pragma unroll
                        for (int i_0 = 0; i_0 < 16; i_0++) {
                            float u0 = fmaxf(sv[4 * i_0], 1.2582912e+07f);
                            float u1 = fmaxf(sv[4 * i_0 + 1], 1.2582912e+07f);
                            float u2 = fmaxf(sv[4 * i_0 + 2], 1.2582912e+07f);
                            float u3 = fmaxf(sv[4 * i_0 + 3], 1.2582912e+07f);
                            uint32_t lo;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo) : "r"(__as_u32(u0)), "r"(__as_u32(u1)));
                            uint32_t hi;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi) : "r"(__as_u32(u2)), "r"(__as_u32(u3)));
#if __CUDA_ARCH__ == 1030
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_3;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_3) : "r"(lo));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_4;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_4) : "r"(hi));
#else
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_5;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_5) : "r"(lo));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_6;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_6) : "r"(hi));
#endif
                            uint32_t word;
#if __CUDA_ARCH__ == 1030
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word) : "h"(_cvt_satfinite_e4m3x2_f16x2_3), "h"(_cvt_satfinite_e4m3x2_f16x2_4));
#else
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word) : "h"(_cvt_satfinite_e4m3x2_f16x2_5), "h"(_cvt_satfinite_e4m3x2_f16x2_6));
#endif
                            uint32_t s0_n;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n) : "r"(sh0), "r"(lo));
                            uint32_t s1_n;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n) : "r"(sh1), "r"(hi));
                            pw_h_0[i_0] = word;
                            sh0 = s0_n;
                            sh1 = s1_n;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_base), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[0])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[1])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[2])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[3])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[4])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[5])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[6])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[7])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[8])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[9])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[10])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[11])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[12])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[13])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[14])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_0[15])));
                        alignas(8) unsigned int pw_h_1[16];
                        #pragma unroll
                        for (int i_1 = 0; i_1 < 16; i_1++) {
                            float u0_1 = fmaxf(sv[64 + 4 * i_1], 1.2582912e+07f);
                            float u1_1 = fmaxf(sv[64 + 4 * i_1 + 1], 1.2582912e+07f);
                            float u2_1 = fmaxf(sv[64 + 4 * i_1 + 2], 1.2582912e+07f);
                            float u3_1 = fmaxf(sv[64 + 4 * i_1 + 3], 1.2582912e+07f);
                            uint32_t lo_1;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_1) : "r"(__as_u32(u0_1)), "r"(__as_u32(u1_1)));
                            uint32_t hi_1;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_1) : "r"(__as_u32(u2_1)), "r"(__as_u32(u3_1)));
#if __CUDA_ARCH__ == 1030
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_5;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_5) : "r"(lo_1));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_6;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_6) : "r"(hi_1));
#else
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_7;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_7) : "r"(lo_1));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_8;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_8) : "r"(hi_1));
#endif
                            uint32_t word_1;
#if __CUDA_ARCH__ == 1030
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word_1) : "h"(_cvt_satfinite_e4m3x2_f16x2_5), "h"(_cvt_satfinite_e4m3x2_f16x2_6));
#else
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word_1) : "h"(_cvt_satfinite_e4m3x2_f16x2_7), "h"(_cvt_satfinite_e4m3x2_f16x2_8));
#endif
                            uint32_t s0_n_1;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_1) : "r"(sh0), "r"(lo_1));
                            uint32_t s1_n_1;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_1) : "r"(sh1), "r"(hi_1));
                            pw_h_1[i_1] = word_1;
                            sh0 = s0_n_1;
                            sh1 = s1_n_1;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_base + 16), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[0])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[1])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[2])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[3])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[4])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[5])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[6])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[7])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[8])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[9])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[10])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[11])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[12])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[13])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[14])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_1[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        if (n_iter + 1 < num_blocks) {
                            mbarrier_wait_cluster(s_full_addr + (half) * 8, _phase_s_full);
                            _phase_s_full ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1030
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                            #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                            #endif
#else
#endif
                            asm volatile(
#if __CUDA_ARCH__ == 1030
                                "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(head_max)
#else
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
#endif
                                : "r"(s_base));
#if __CUDA_ARCH__ == 1030
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
#else
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
                        }
                        float2 block_sum = add_f32x2(__half22float2(__as_f16x2(sh0)), __half22float2(__as_f16x2(sh1)));
                        float tot_sum = block_sum.x + block_sum.y;
                        mbarrier_wait(corr_done_addr + (half) * 8, _phase_corr_done);
                        _phase_corr_done ^= 1;
                        sLastSum[half * 128 + row] = tot_sum;
                        row_sum = __fmaf_rn(row_sum, alpha, tot_sum);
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
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                            :: "r"((s_empty_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        int valid_count = row_limit - (n_iter_1 * 256 + half * 128);
                        if (valid_count < 0) {
                            valid_count = 0;
                        }
                        if (valid_count < 128) {
#if __CUDA_ARCH__ == 1030
                            uint32_t _thresh_mask_7;
                            {
                                int _lim_8 = valid_count;
                                if (_lim_8 <= 0) { _thresh_mask_7 = 0u; }
                                else if (_lim_8 >= 32) { _thresh_mask_7 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_7) : "r"(_lim_8));
                                }
                            }
                            if (!(_thresh_mask_7 & (1u << 0))) sv[0] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 1))) sv[1] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 2))) sv[2] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 3))) sv[3] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 4))) sv[4] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 5))) sv[5] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 6))) sv[6] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 7))) sv[7] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 8))) sv[8] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 9))) sv[9] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 10))) sv[10] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 11))) sv[11] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 12))) sv[12] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 13))) sv[13] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 14))) sv[14] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 15))) sv[15] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 16))) sv[16] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 17))) sv[17] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 18))) sv[18] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 19))) sv[19] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 20))) sv[20] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 21))) sv[21] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 22))) sv[22] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 23))) sv[23] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 24))) sv[24] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 25))) sv[25] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 26))) sv[26] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 27))) sv[27] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 28))) sv[28] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 29))) sv[29] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 30))) sv[30] = -CUDART_INF_F;
                            if (!(_thresh_mask_7 & (1u << 31))) sv[31] = -CUDART_INF_F;
#else
#endif
                            uint32_t _thresh_mask_9;
                            {
#if __CUDA_ARCH__ == 1030
                                int _lim_10 = valid_count - 32;
#else
                                int _lim_10 = valid_count;
#endif
                                if (_lim_10 <= 0) { _thresh_mask_9 = 0u; }
                                else if (_lim_10 >= 32) { _thresh_mask_9 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_9) : "r"(_lim_10));
                                }
                            }
#if __CUDA_ARCH__ == 1030
                            if (!(_thresh_mask_9 & (1u << 0))) sv[32] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 1))) sv[33] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 2))) sv[34] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 3))) sv[35] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 4))) sv[36] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 5))) sv[37] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 6))) sv[38] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 7))) sv[39] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 8))) sv[40] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 9))) sv[41] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 10))) sv[42] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 11))) sv[43] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 12))) sv[44] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 13))) sv[45] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 14))) sv[46] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 15))) sv[47] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 16))) sv[48] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 17))) sv[49] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 18))) sv[50] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 19))) sv[51] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 20))) sv[52] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 21))) sv[53] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 22))) sv[54] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 23))) sv[55] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 24))) sv[56] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 25))) sv[57] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 26))) sv[58] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 27))) sv[59] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 28))) sv[60] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 29))) sv[61] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 30))) sv[62] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 31))) sv[63] = -CUDART_INF_F;
#else
                            if (!(_thresh_mask_9 & (1u << 0))) sv[0] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 1))) sv[1] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 2))) sv[2] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 3))) sv[3] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 4))) sv[4] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 5))) sv[5] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 6))) sv[6] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 7))) sv[7] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 8))) sv[8] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 9))) sv[9] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 10))) sv[10] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 11))) sv[11] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 12))) sv[12] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 13))) sv[13] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 14))) sv[14] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 15))) sv[15] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 16))) sv[16] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 17))) sv[17] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 18))) sv[18] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 19))) sv[19] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 20))) sv[20] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 21))) sv[21] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 22))) sv[22] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 23))) sv[23] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 24))) sv[24] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 25))) sv[25] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 26))) sv[26] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 27))) sv[27] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 28))) sv[28] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 29))) sv[29] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 30))) sv[30] = -CUDART_INF_F;
                            if (!(_thresh_mask_9 & (1u << 31))) sv[31] = -CUDART_INF_F;
#endif
                            uint32_t _thresh_mask_11;
                            {
#if __CUDA_ARCH__ == 1030
                                int _lim_12 = valid_count - 64;
#else
                                int _lim_12 = valid_count - 32;
#endif
                                if (_lim_12 <= 0) { _thresh_mask_11 = 0u; }
                                else if (_lim_12 >= 32) { _thresh_mask_11 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_11) : "r"(_lim_12));
                                }
                            }
#if __CUDA_ARCH__ == 1030
                            if (!(_thresh_mask_11 & (1u << 0))) sv[64] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 1))) sv[65] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 2))) sv[66] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 3))) sv[67] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 4))) sv[68] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 5))) sv[69] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 6))) sv[70] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 7))) sv[71] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 8))) sv[72] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 9))) sv[73] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 10))) sv[74] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 11))) sv[75] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 12))) sv[76] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 13))) sv[77] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 14))) sv[78] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 15))) sv[79] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 16))) sv[80] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 17))) sv[81] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 18))) sv[82] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 19))) sv[83] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 20))) sv[84] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 21))) sv[85] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 22))) sv[86] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 23))) sv[87] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 24))) sv[88] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 25))) sv[89] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 26))) sv[90] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 27))) sv[91] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 28))) sv[92] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 29))) sv[93] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 30))) sv[94] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 31))) sv[95] = -CUDART_INF_F;
#else
                            if (!(_thresh_mask_11 & (1u << 0))) sv[32] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 1))) sv[33] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 2))) sv[34] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 3))) sv[35] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 4))) sv[36] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 5))) sv[37] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 6))) sv[38] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 7))) sv[39] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 8))) sv[40] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 9))) sv[41] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 10))) sv[42] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 11))) sv[43] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 12))) sv[44] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 13))) sv[45] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 14))) sv[46] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 15))) sv[47] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 16))) sv[48] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 17))) sv[49] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 18))) sv[50] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 19))) sv[51] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 20))) sv[52] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 21))) sv[53] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 22))) sv[54] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 23))) sv[55] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 24))) sv[56] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 25))) sv[57] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 26))) sv[58] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 27))) sv[59] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 28))) sv[60] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 29))) sv[61] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 30))) sv[62] = -CUDART_INF_F;
                            if (!(_thresh_mask_11 & (1u << 31))) sv[63] = -CUDART_INF_F;
#endif
                            uint32_t _thresh_mask_13;
                            {
#if __CUDA_ARCH__ == 1030
                                int _lim_14 = valid_count - 96;
#else
                                int _lim_14 = valid_count - 64;
#endif
                                if (_lim_14 <= 0) { _thresh_mask_13 = 0u; }
                                else if (_lim_14 >= 32) { _thresh_mask_13 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_13) : "r"(_lim_14));
                                }
                            }
#if __CUDA_ARCH__ == 1030
                            if (!(_thresh_mask_13 & (1u << 0))) sv[96] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 1))) sv[97] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 2))) sv[98] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 3))) sv[99] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 4))) sv[100] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 5))) sv[101] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 6))) sv[102] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 7))) sv[103] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 8))) sv[104] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 9))) sv[105] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 10))) sv[106] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 11))) sv[107] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 12))) sv[108] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 13))) sv[109] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 14))) sv[110] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 15))) sv[111] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 16))) sv[112] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 17))) sv[113] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 18))) sv[114] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 19))) sv[115] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 20))) sv[116] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 21))) sv[117] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 22))) sv[118] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 23))) sv[119] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 24))) sv[120] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 25))) sv[121] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 26))) sv[122] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 27))) sv[123] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 28))) sv[124] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 29))) sv[125] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 30))) sv[126] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 31))) sv[127] = -CUDART_INF_F;
#else
                            if (!(_thresh_mask_13 & (1u << 0))) sv[64] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 1))) sv[65] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 2))) sv[66] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 3))) sv[67] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 4))) sv[68] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 5))) sv[69] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 6))) sv[70] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 7))) sv[71] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 8))) sv[72] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 9))) sv[73] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 10))) sv[74] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 11))) sv[75] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 12))) sv[76] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 13))) sv[77] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 14))) sv[78] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 15))) sv[79] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 16))) sv[80] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 17))) sv[81] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 18))) sv[82] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 19))) sv[83] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 20))) sv[84] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 21))) sv[85] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 22))) sv[86] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 23))) sv[87] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 24))) sv[88] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 25))) sv[89] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 26))) sv[90] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 27))) sv[91] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 28))) sv[92] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 29))) sv[93] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 30))) sv[94] = -CUDART_INF_F;
                            if (!(_thresh_mask_13 & (1u << 31))) sv[95] = -CUDART_INF_F;
                            uint32_t _thresh_mask_15;
                            {
                                int _lim_16 = valid_count - 96;
                                if (_lim_16 <= 0) { _thresh_mask_15 = 0u; }
                                else if (_lim_16 >= 32) { _thresh_mask_15 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_15) : "r"(_lim_16));
                                }
                            }
                            if (!(_thresh_mask_15 & (1u << 0))) sv[96] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 1))) sv[97] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 2))) sv[98] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 3))) sv[99] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 4))) sv[100] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 5))) sv[101] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 6))) sv[102] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 7))) sv[103] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 8))) sv[104] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 9))) sv[105] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 10))) sv[106] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 11))) sv[107] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 12))) sv[108] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 13))) sv[109] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 14))) sv[110] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 15))) sv[111] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 16))) sv[112] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 17))) sv[113] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 18))) sv[114] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 19))) sv[115] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 20))) sv[116] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 21))) sv[117] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 22))) sv[118] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 23))) sv[119] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 24))) sv[120] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 25))) sv[121] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 26))) sv[122] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 27))) sv[123] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 28))) sv[124] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 29))) sv[125] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 30))) sv[126] = -CUDART_INF_F;
                            if (!(_thresh_mask_15 & (1u << 31))) sv[127] = -CUDART_INF_F;
#endif
                        }
#if __CUDA_ARCH__ == 1030
                        float2 _reg_reduce_max2_16 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_16);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_16);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_16);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_16);
                        float _reg_array_reduce_15 = row_max_reduce(_reg_reduce_max2_16);
                        tile_max_1 = _reg_array_reduce_15;
#else
                        float2 _reg_reduce_max2_18 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_18);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_18);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_18);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_18);
                        float _reg_array_reduce_17 = row_max_reduce(_reg_reduce_max2_18);
                        tile_max_1 = _reg_array_reduce_17;
#endif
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
#if __CUDA_ARCH__ == 1030
                        float _exp2_17 = approx_exp2(log_alpha_1);
                        float alpha_1 = ((log_alpha_1 >= -0.8073549f) ? 1.0f : _exp2_17);
#else
                        float _exp2_19 = approx_exp2(log_alpha_1);
                        float alpha_1 = ((log_alpha_1 >= -0.8073549f) ? 1.0f : _exp2_19);
#endif
                        row_max = chosen_1;
                        sScale[half * 128 + row] = alpha_1;
                        mbarrier_arrive(corr_sig_addr + (half) * 8);
#if __CUDA_ARCH__ == 1030
                        const float2 _fma_b2_18 = {c1024_1, c1024_1};
                        const float2 _fma_c2_19 = {bias_m_1, bias_m_1};
#else
                        const float2 _fma_b2_20 = {c1024_1, c1024_1};
                        const float2 _fma_c2_21 = {bias_m_1, bias_m_1};
#endif
                        #pragma unroll
                        for (int _lf = 0; _lf < 64; _lf++)
#if __CUDA_ARCH__ == 1030
                            fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_18, _fma_c2_19);
#else
                            fma_f32x2_inplace(&reinterpret_cast<float2*>(sv)[_lf], _fma_b2_20, _fma_c2_21);
#endif
                        unsigned int sh0_1 = 0;
                        unsigned int sh1_1 = 0;
                        if (n_iter_1 > 0) {
                            int _parity_pv_done_1 = (int)((unsigned int)blk % 2) ^ 1;
                            mbarrier_wait_cluster(pv_done_addr + (half) * 8, _parity_pv_done_1);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        alignas(8) unsigned int pw_h_2[16];
                        #pragma unroll
                        for (int i_2 = 0; i_2 < 16; i_2++) {
                            float u0_2 = fmaxf(sv[4 * i_2], 1.2582912e+07f);
                            float u1_2 = fmaxf(sv[4 * i_2 + 1], 1.2582912e+07f);
                            float u2_2 = fmaxf(sv[4 * i_2 + 2], 1.2582912e+07f);
                            float u3_2 = fmaxf(sv[4 * i_2 + 3], 1.2582912e+07f);
                            uint32_t lo_2;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_2) : "r"(__as_u32(u0_2)), "r"(__as_u32(u1_2)));
                            uint32_t hi_2;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_2) : "r"(__as_u32(u2_2)), "r"(__as_u32(u3_2)));
#if __CUDA_ARCH__ == 1030
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_20;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_20) : "r"(lo_2));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_21;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_21) : "r"(hi_2));
#else
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(lo_2));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(hi_2));
#endif
                            uint32_t word_2;
#if __CUDA_ARCH__ == 1030
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word_2) : "h"(_cvt_satfinite_e4m3x2_f16x2_20), "h"(_cvt_satfinite_e4m3x2_f16x2_21));
#else
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word_2) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
#endif
                            uint32_t s0_n_2;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_2) : "r"(sh0_1), "r"(lo_2));
                            uint32_t s1_n_2;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_2) : "r"(sh1_1), "r"(hi_2));
                            pw_h_2[i_2] = word_2;
                            sh0_1 = s0_n_2;
                            sh1_1 = s1_n_2;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_base), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[0])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[1])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[2])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[3])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[4])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[5])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[6])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[7])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[8])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[9])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[10])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[11])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[12])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[13])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[14])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_2[15])));
                        alignas(8) unsigned int pw_h_3[16];
                        #pragma unroll
                        for (int i_3 = 0; i_3 < 16; i_3++) {
                            float u0_3 = fmaxf(sv[64 + 4 * i_3], 1.2582912e+07f);
                            float u1_3 = fmaxf(sv[64 + 4 * i_3 + 1], 1.2582912e+07f);
                            float u2_3 = fmaxf(sv[64 + 4 * i_3 + 2], 1.2582912e+07f);
                            float u3_3 = fmaxf(sv[64 + 4 * i_3 + 3], 1.2582912e+07f);
                            uint32_t lo_3;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo_3) : "r"(__as_u32(u0_3)), "r"(__as_u32(u1_3)));
                            uint32_t hi_3;
                            asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(hi_3) : "r"(__as_u32(u2_3)), "r"(__as_u32(u3_3)));
#if __CUDA_ARCH__ == 1030
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_22;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_22) : "r"(lo_3));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_23;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_23) : "r"(hi_3));
#else
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_24;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_24) : "r"(lo_3));
                            uint16_t _cvt_satfinite_e4m3x2_f16x2_25;
                            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(_cvt_satfinite_e4m3x2_f16x2_25) : "r"(hi_3));
#endif
                            uint32_t word_3;
#if __CUDA_ARCH__ == 1030
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word_3) : "h"(_cvt_satfinite_e4m3x2_f16x2_22), "h"(_cvt_satfinite_e4m3x2_f16x2_23));
#else
                            asm("mov.b32 %0, {%1, %2};" : "=r"(word_3) : "h"(_cvt_satfinite_e4m3x2_f16x2_24), "h"(_cvt_satfinite_e4m3x2_f16x2_25));
#endif
                            uint32_t s0_n_3;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s0_n_3) : "r"(sh0_1), "r"(lo_3));
                            uint32_t s1_n_3;
                            asm("add.f16x2 %0, %1, %2;" : "=r"(s1_n_3) : "r"(sh1_1), "r"(hi_3));
                            pw_h_3[i_3] = word_3;
                            sh0_1 = s0_n_3;
                            sh1_1 = s1_n_3;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_base + 16), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[0])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[1])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[2])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[3])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[4])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[5])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[6])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[7])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[8])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[9])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[10])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[11])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[12])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[13])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[14])), "r"(*reinterpret_cast<const uint32_t*>(&pw_h_3[15])));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + (half) * 8) & 0xFEFFFFFF) : "memory");
                        if (n_iter_1 + 1 < num_blocks) {
                            mbarrier_wait_cluster(s_full_addr + (half) * 8, _phase_s_full);
                            _phase_s_full ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
#if __CUDA_ARCH__ == 1030
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                            #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                            #endif
#else
#endif
                            asm volatile(
#if __CUDA_ARCH__ == 1030
                                "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, [%33];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31]), "=f"(head_max)
#else
                                "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
#endif
                                : "r"(s_base));
#if __CUDA_ARCH__ == 1030
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
#else
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
                        }
                        float2 block_sum_1 = add_f32x2(__half22float2(__as_f16x2(sh0_1)), __half22float2(__as_f16x2(sh1_1)));
                        float tot_sum_1 = block_sum_1.x + block_sum_1.y;
                        mbarrier_wait(corr_done_addr + (half) * 8, _phase_corr_done);
                        _phase_corr_done ^= 1;
                        sLastSum[half * 128 + row] = tot_sum_1;
                        row_sum = __fmaf_rn(row_sum, alpha_1, tot_sum_1);
                        blk += 1;
                        row_max = row_max;
                        row_sum = row_sum;
                    }
                    int _parity_pv_done_2 = (int)((unsigned int)blk % 2) ^ 1;
                    mbarrier_wait_cluster(pv_done_addr, _parity_pv_done_2);
                    int _parity_pv_done_3 = (int)((unsigned int)blk % 2) ^ 1;
                    mbarrier_wait_cluster(pv_done_addr + 8, _parity_pv_done_3);
                    sScale[half * 128 + row] = row_max;
                    sSum[half * 128 + row] = row_sum;
                    asm volatile("barrier.sync 2, 256;" ::: "memory");
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float a0 = sScale[row];
                    float a1 = sScale[128 + row];
                    float l0 = sSum[row];
                    float l1 = sSum[128 + row];
                    float m = fmaxf(a0, a1);
#if __CUDA_ARCH__ == 1030
                    float _exp2_24 = approx_exp2(a0 - m);
                    float f0 = ((a0 > -CUDART_INF_F) ? _exp2_24 : 0.0f);
                    float _exp2_25 = approx_exp2(a1 - m);
                    float f1 = ((a1 > -CUDART_INF_F) ? _exp2_25 : 0.0f);
#else
                    float _exp2_26 = approx_exp2(a0 - m);
                    float f0 = ((a0 > -CUDART_INF_F) ? _exp2_26 : 0.0f);
                    float _exp2_27 = approx_exp2(a1 - m);
                    float f1 = ((a1 > -CUDART_INF_F) ? _exp2_27 : 0.0f);
#endif
                    float total_sum = f0 * l0 + f1 * l1;
                    int has_mass = ((total_sum > 0.0f && total_sum == total_sum) ? 1 : 0);
#if __CUDA_ARCH__ == 1030
                    float _rcp_26 = approx_rcp(total_sum);
                    float final_scale = ((has_mass == 1) ? _rcp_26 : 0.0f);
#else
                    float _rcp_28 = approx_rcp(total_sum);
                    float final_scale = ((has_mass == 1) ? _rcp_28 : 0.0f);
#endif
                    float g0 = f0 * final_scale;
                    float g1 = f1 * final_scale;
                    int o_base0 = taddr + (unsigned int)(256 + half * 32) + lane_off;
                    int vs_base = bh_kv * 64 + half * 32;
                    float last_s0 = 0.0f;
                    float last_s1 = 0.0f;
                    last_s0 = sLastSum[row];
                    last_s1 = sLastSum[128 + row];
                    int last_kb0 = (num_blocks - 1) * 2;
                    int vm0_base = ((1) ? (kbase + last_kb0) * 64 + half * 32 : vs_base);
                    int vm1_base = ((1) ? (kbase + last_kb0 + 1) * 64 + half * 32 : vs_base);
                    int use_tma = ((is_varlen == 0 && cta_tok0 + 128 <= s_q) ? 1 : 0);
                    if (use_tma == 1) {
                        if (warp == 0) {
                            if (elect_sync()) {
                                asm volatile("cp.async.bulk.wait_group.read 0;");
                            }
                        }
                        asm volatile("barrier.sync 2, 256;" ::: "memory");
                        int slab_addr = smem_o_addr + (unsigned int)((0) ? half * 16384 : 0);
                        int col_byte_base = ((0) ? 0 : half * 64);
                        #pragma unroll
                        for (int col = 0; col < 2; col++) {
                            alignas(8) unsigned int packed[8];
                            alignas(8) float vs[16];
                            alignas(8) float vm0[16];
                            alignas(8) float vm1[16];
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16) + 0);
                                vs[0 + 0] = _v4.x;
                                vs[0 + 1] = _v4.y;
                                vs[0 + 2] = _v4.z;
                                vs[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col * 16) + 0);
                                vm0[0 + 0] = _v4.x;
                                vm0[0 + 1] = _v4.y;
                                vm0[0 + 2] = _v4.z;
                                vm0[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col * 16) + 0);
                                vm1[0 + 0] = _v4.x;
                                vm1[0 + 1] = _v4.y;
                                vm1[0 + 2] = _v4.z;
                                vm1[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16 + 4) + 0);
                                vs[4 + 0] = _v4.x;
                                vs[4 + 1] = _v4.y;
                                vs[4 + 2] = _v4.z;
                                vs[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col * 16 + 4) + 0);
                                vm0[4 + 0] = _v4.x;
                                vm0[4 + 1] = _v4.y;
                                vm0[4 + 2] = _v4.z;
                                vm0[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col * 16 + 4) + 0);
                                vm1[4 + 0] = _v4.x;
                                vm1[4 + 1] = _v4.y;
                                vm1[4 + 2] = _v4.z;
                                vm1[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16 + 8) + 0);
                                vs[8 + 0] = _v4.x;
                                vs[8 + 1] = _v4.y;
                                vs[8 + 2] = _v4.z;
                                vs[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col * 16 + 8) + 0);
                                vm0[8 + 0] = _v4.x;
                                vm0[8 + 1] = _v4.y;
                                vm0[8 + 2] = _v4.z;
                                vm0[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col * 16 + 8) + 0);
                                vm1[8 + 0] = _v4.x;
                                vm1[8 + 1] = _v4.y;
                                vm1[8 + 2] = _v4.z;
                                vm1[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col * 16 + 12) + 0);
                                vs[12 + 0] = _v4.x;
                                vs[12 + 1] = _v4.y;
                                vs[12 + 2] = _v4.z;
                                vs[12 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col * 16 + 12) + 0);
                                vm0[12 + 0] = _v4.x;
                                vm0[12 + 1] = _v4.y;
                                vm0[12 + 2] = _v4.z;
                                vm0[12 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col * 16 + 12) + 0);
                                vm1[12 + 0] = _v4.x;
                                vm1[12 + 1] = _v4.y;
                                vm1[12 + 2] = _v4.z;
                                vm1[12 + 3] = _v4.w;
                            }
                            alignas(8) float o0[16];
                            alignas(8) float o1[16];
                            tmem_ld_x16(&o0[0], o_base0 + col * 16);
                            tmem_ld_x16(&o1[0], o_base0 + (64 + col * 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            #pragma unroll
                            for (int k = 0; k < 16; k++) {
                                float v0 = __fmaf_rn(o0[k], vs[k], last_s0 * vm0[k]);
                                float v1 = __fmaf_rn(o1[k], vs[k], last_s1 * vm1[k]);
                                o0[k] = ((has_mass == 1) ? __fmaf_rn(v0, g0, v1 * g1) : 0.0f);
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 8; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0[_lp*2 + 0], o0[_lp*2+1 + 0]));
                                packed[_lp] = *(uint32_t*)&_bf2;
                            }
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((slab_addr + (row * 128 + (col_byte_base + col * 32) ^ (row * 128 + (col_byte_base + col * 32) >> 7 & 7) << 4))), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((slab_addr + (row * 128 + (col_byte_base + col * 32 + 16) ^ (row * 128 + (col_byte_base + col * 32 + 16) >> 7 & 7) << 4))), "r"(packed[4]), "r"(packed[5]), "r"(packed[6]), "r"(packed[7]) : "memory");
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("barrier.sync 2, 256;" ::: "memory");
                        if (warp == 0) {
                            if (elect_sync()) {
                                tma_store_4d((&O), 0, cta_tok0, h_q, batch, smem_o_addr + 0);
                                asm volatile("cp.async.bulk.commit_group;");
                            }
                        }
                    } else {
                        int o_row_off = ((is_varlen != 0) ? q_start * o_stride_s : batch * o_stride_b) + h_q * o_stride_h + tok * o_stride_s;
                        #pragma unroll
                        for (int col_1 = 0; col_1 < 2; col_1++) {
                            alignas(8) unsigned int packed_1[8];
                            alignas(8) float vs_1[16];
                            alignas(8) float vm0_1[16];
                            alignas(8) float vm1_1[16];
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16) + 0);
                                vs_1[0 + 0] = _v4.x;
                                vs_1[0 + 1] = _v4.y;
                                vs_1[0 + 2] = _v4.z;
                                vs_1[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col_1 * 16) + 0);
                                vm0_1[0 + 0] = _v4.x;
                                vm0_1[0 + 1] = _v4.y;
                                vm0_1[0 + 2] = _v4.z;
                                vm0_1[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col_1 * 16) + 0);
                                vm1_1[0 + 0] = _v4.x;
                                vm1_1[0 + 1] = _v4.y;
                                vm1_1[0 + 2] = _v4.z;
                                vm1_1[0 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16 + 4) + 0);
                                vs_1[4 + 0] = _v4.x;
                                vs_1[4 + 1] = _v4.y;
                                vs_1[4 + 2] = _v4.z;
                                vs_1[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col_1 * 16 + 4) + 0);
                                vm0_1[4 + 0] = _v4.x;
                                vm0_1[4 + 1] = _v4.y;
                                vm0_1[4 + 2] = _v4.z;
                                vm0_1[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col_1 * 16 + 4) + 0);
                                vm1_1[4 + 0] = _v4.x;
                                vm1_1[4 + 1] = _v4.y;
                                vm1_1[4 + 2] = _v4.z;
                                vm1_1[4 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16 + 8) + 0);
                                vs_1[8 + 0] = _v4.x;
                                vs_1[8 + 1] = _v4.y;
                                vs_1[8 + 2] = _v4.z;
                                vs_1[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col_1 * 16 + 8) + 0);
                                vm0_1[8 + 0] = _v4.x;
                                vm0_1[8 + 1] = _v4.y;
                                vm0_1[8 + 2] = _v4.z;
                                vm0_1[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col_1 * 16 + 8) + 0);
                                vm1_1[8 + 0] = _v4.x;
                                vm1_1[8 + 1] = _v4.y;
                                vm1_1[8 + 2] = _v4.z;
                                vm1_1[8 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (vs_base + col_1 * 16 + 12) + 0);
                                vs_1[12 + 0] = _v4.x;
                                vs_1[12 + 1] = _v4.y;
                                vs_1[12 + 2] = _v4.z;
                                vs_1[12 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm0_base + col_1 * 16 + 12) + 0);
                                vm0_1[12 + 0] = _v4.x;
                                vm0_1[12 + 1] = _v4.y;
                                vm0_1[12 + 2] = _v4.z;
                                vm0_1[12 + 3] = _v4.w;
                            }
                            {
                                float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (vm1_base + col_1 * 16 + 12) + 0);
                                vm1_1[12 + 0] = _v4.x;
                                vm1_1[12 + 1] = _v4.y;
                                vm1_1[12 + 2] = _v4.z;
                                vm1_1[12 + 3] = _v4.w;
                            }
                            alignas(8) float o0_1[16];
                            alignas(8) float o1_1[16];
                            tmem_ld_x16(&o0_1[0], o_base0 + col_1 * 16);
                            tmem_ld_x16(&o1_1[0], o_base0 + (64 + col_1 * 16));
                            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                            #pragma unroll
                            for (int k_1 = 0; k_1 < 16; k_1++) {
                                float v0_1 = __fmaf_rn(o0_1[k_1], vs_1[k_1], last_s0 * vm0_1[k_1]);
                                float v1_1 = __fmaf_rn(o1_1[k_1], vs_1[k_1], last_s1 * vm1_1[k_1]);
                                o0_1[k_1] = ((has_mass == 1) ? __fmaf_rn(v0_1, g0, v1_1 * g1) : 0.0f);
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 8; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o0_1[_lp*2 + 0], o0_1[_lp*2+1 + 0]));
                                packed_1[_lp] = *(uint32_t*)&_bf2;
                            }
                            if (tok < s_q) {
                                int o_elem = o_row_off + half * 32 + col_1 * 16;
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
                    for (int col_2 = 0; col_2 < 2; col_2++) {
                        int o_elem_1 = o_row_off_1 + half * 32 + col_2 * 16;
                        reinterpret_cast<int4*>(O_ptr + o_elem_1)[0] = reinterpret_cast<int4*>(zpack)[0];
                        reinterpret_cast<int4*>(O_ptr + (o_elem_1 + 8))[0] = reinterpret_cast<int4*>(zpack)[0];
                    }
                }
                mbarrier_wait_cluster(work_full_addr + (work_stage) * 8, _phase_work_full);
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
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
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
                    if (row_1 < 64) {
                        float _rcp_0 = __frcp_rn(v_scale[bh_kv_1 * 64 + row_1]);
                        sInvVs[row_1] = _rcp_0;
                    }
                    asm volatile("barrier.sync 3, 128;" ::: "memory");
                    #pragma unroll 1
                    for (int n_iter_2 = 0; n_iter_2 < num_blocks_1; n_iter_2++) {
                        mbarrier_wait_hint(corr_sig_addr, _phase_corr_sig_0, 1000000);
                        _phase_corr_sig_0 ^= 1;
                        float scale = sScale[row_1];
                        float prev_sum = 0.0f;
                        if (n_iter_2 > 0) {
                            prev_sum = sLastSum[row_1];
                        }
                        mbarrier_arrive(corr_done_addr);
                        if (n_iter_2 > 0) {
                            int kb_prev = (n_iter_2 - 1) * 2;
                            int vm_prev_base = (bh_kv_1 * num_kv_blocks + kb_prev) * 64;
                            if (row_1 < 64) {
                                sVm0[row_1] = v_mean_head[vm_prev_base + row_1] * sInvVs[row_1];
                            }
                            mbarrier_wait_cluster_hint(pv_done_addr, _phase_pv_done_0, 1000000);
                            _phase_pv_done_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            asm volatile("barrier.sync 3, 128;" ::: "memory");
                            int _warp_vote_1 = __any_sync(0xFFFFFFFF, scale < 1.0f || prev_sum > 0.0f);
                            if (_warp_vote_1 != 0) {
                                float ps_s = prev_sum * scale;
                                float2 sc_x2 = make_float2(scale, scale);
                                float2 ps_x2 = make_float2(ps_s, ps_s);
                                #pragma unroll
                                for (int cr_col = 0; cr_col < 4; cr_col++) {
                                    int c_off = cr_col * 16;
                                    int cr_addr = taddr + 256 + lane_off_1 + (unsigned int)c_off;
                                    alignas(8) float acc[16];
                                    tmem_ld_x16(&acc[0], cr_addr);
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    #pragma unroll
                                    for (int j2 = 0; j2 < 8; j2++) {
                                        int jj = 2 * j2;
                                        float2 vm_x2 = make_float2(sVm0[c_off + jj], sVm0[c_off + jj + 1]);
                                        float2 a_x2 = make_float2(acc[jj], acc[jj + 1]);
                                        float2 r_x2 = fma_f32x2_rn_noftz(ps_x2, vm_x2, mul_f32x2_noftz(a_x2, sc_x2));
                                        acc[jj] = r_x2.x;
                                        acc[jj + 1] = r_x2.y;
                                    }
                                    tmem_st_x16_f32(cr_addr, acc);
                                }
                                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            }
                            asm volatile("barrier.sync 3, 128;" ::: "memory");
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr) & 0xFEFFFFFF) : "memory");
                        mbarrier_wait_hint(corr_sig_addr + 8, _phase_corr_sig_1, 1000000);
                        _phase_corr_sig_1 ^= 1;
                        float scale_0 = sScale[128 + row_1];
                        float prev_sum_0 = 0.0f;
                        if (n_iter_2 > 0) {
                            prev_sum_0 = sLastSum[128 + row_1];
                        }
                        mbarrier_arrive(corr_done_addr + 8);
                        if (n_iter_2 > 0) {
                            int kb_prev_1 = (n_iter_2 - 1) * 2 + 1;
                            int vm_prev_base_1 = (bh_kv_1 * num_kv_blocks + kb_prev_1) * 64;
                            if (row_1 < 64) {
                                sVm1[row_1] = v_mean_head[vm_prev_base_1 + row_1] * sInvVs[row_1];
                            }
                            mbarrier_wait_cluster_hint(pv_done_addr + 8, _phase_pv_done_1, 1000000);
                            _phase_pv_done_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            asm volatile("barrier.sync 3, 128;" ::: "memory");
                            int _warp_vote_2 = __any_sync(0xFFFFFFFF, scale_0 < 1.0f || prev_sum_0 > 0.0f);
                            if (_warp_vote_2 != 0) {
                                float ps_s_1 = prev_sum_0 * scale_0;
                                float2 sc_x2_1 = make_float2(scale_0, scale_0);
                                float2 ps_x2_1 = make_float2(ps_s_1, ps_s_1);
                                #pragma unroll
                                for (int cr_col_1 = 0; cr_col_1 < 4; cr_col_1++) {
                                    int c_off_1 = cr_col_1 * 16;
                                    int cr_addr_1 = taddr + 320 + lane_off_1 + (unsigned int)c_off_1;
                                    alignas(8) float acc_1[16];
                                    tmem_ld_x16(&acc_1[0], cr_addr_1);
                                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                    #pragma unroll
                                    for (int j2_1 = 0; j2_1 < 8; j2_1++) {
                                        int jj_1 = 2 * j2_1;
                                        float2 vm_x2_1 = make_float2(sVm1[c_off_1 + jj_1], sVm1[c_off_1 + jj_1 + 1]);
                                        float2 a_x2_1 = make_float2(acc_1[jj_1], acc_1[jj_1 + 1]);
                                        float2 r_x2_1 = fma_f32x2_rn_noftz(ps_x2_1, vm_x2_1, mul_f32x2_noftz(a_x2_1, sc_x2_1));
                                        acc_1[jj_1] = r_x2_1.x;
                                        acc_1[jj_1 + 1] = r_x2_1.y;
                                    }
                                    tmem_st_x16_f32(cr_addr_1, acc_1);
                                }
                                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            }
                            asm volatile("barrier.sync 3, 128;" ::: "memory");
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
                            :: "r"((p_full_addr + 8) & 0xFEFFFFFF) : "memory");
                        blk_1 += 1;
                    }
                    mbarrier_wait_cluster_hint(pv_done_addr, _phase_pv_done_0, 1000000);
                    _phase_pv_done_0 ^= 1;
                    mbarrier_wait_cluster_hint(pv_done_addr + 8, _phase_pv_done_1, 1000000);
                    _phase_pv_done_1 ^= 1;
                }
                mbarrier_wait_cluster(work_full_addr + (work_stage_1) * 8, _phase_work_full_1);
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
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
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
                            mbarrier_wait_cluster_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_cluster_hint(s_empty_addr, _phase_s_empty_0, 1000000);
                            _phase_s_empty_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage) * 1024);
                            int b_lo = make_warp_uniform((((smem_k0_addr) >> 4) & 0x3FFF) + (k_stage) * 1536);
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
                    :: "r"(a_lo), "r"(b_lo), "r"(tmem_scores_0), "r"(0) : "memory");
                            int ac_lo = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage) * 1024);
                            int bc_lo = make_warp_uniform((((smem_kc0_addr) >> 4) & 0x3FFF) + (k_stage) * 1536);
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
                            if (k_stage == 5) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                        #pragma unroll 1
                        for (int n_iter_3 = 0; n_iter_3 < num_blocks_2 - 2; n_iter_3++) {
                            mbarrier_wait_cluster_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_cluster_hint(p_full_addr, _phase_p_full_0, 1000000);
                            _phase_p_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_1 = ((((smem_v0_addr) >> 4) & 0x3FFF) | 0x1000000) + (k_stage) * 1536;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0xC0004010;\n\t"
                    "mov.b32 id, 269549584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(b_lo_1), "r"(tmem_probs_0), "r"(((n_iter_3 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr, (uint16_t)(3));
                            mbarrier_wait_cluster_hint(s_empty_addr, _phase_s_empty_0, 1000000);
                            _phase_s_empty_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_1 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage) * 1024);
                            int b_lo_0 = make_warp_uniform((((smem_k0_addr) >> 4) & 0x3FFF) + (k_stage) * 1536);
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
                    :: "r"(a_lo_1), "r"(b_lo_0), "r"(tmem_scores_0), "r"(0) : "memory");
                            int ac_lo_1 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage) * 1024);
                            int bc_lo_1 = make_warp_uniform((((smem_kc0_addr) >> 4) & 0x3FFF) + (k_stage) * 1536);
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
                            if (k_stage == 5) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                        elect_commit_cg2_multicast(q_empty_addr + (q_stage) * 8, (uint16_t)(3));
                        q_stage += 1;
                        if (q_stage == 2) { q_stage = 0; _phase_q_full ^= 1; }
                        #pragma unroll 1
                        for (int tail_iter = 0; tail_iter < lead; tail_iter++) {
                            mbarrier_wait_cluster_hint(kv_full_addr + (k_stage) * 8, _phase_kv_full, 1000000);
                            mbarrier_wait_cluster_hint(p_full_addr, _phase_p_full_0, 1000000);
                            _phase_p_full_0 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_2 = ((((smem_v0_addr) >> 4) & 0x3FFF) | 0x1000000) + (k_stage) * 1536;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0xC0004010;\n\t"
                    "mov.b32 id, 269549584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(b_lo_2), "r"(tmem_probs_0), "r"(((((num_blocks_2 - lead + tail_iter == 0) ? 1 : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr, (uint16_t)(3));
                            pv_gen += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage) * 8, (uint16_t)(3));
                            k_stage += 1;
                            if (k_stage == 5) { k_stage = 0; _phase_kv_full ^= 1; }
                        }
                    }
                    mbarrier_wait_cluster(work_full_addr + (work_stage_2) * 8, _phase_work_full_2);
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
                        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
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
                    mbarrier_wait_cluster(q_empty_addr + (q_stage_1) * 8, _phase_q_empty);
                    if (elect_sync()) {
                        // TMA complete_tx publishes the payload. This arrival only counts bytes.
                        asm volatile(
                            "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        int q_row_cta = q0_3 + cta_rank * 128;
                        tma_3d_gmem2smem_cta2(smem_q_addr + q_stage_1 * 16384, (&Q8), 0, q_row_cta, bh_q_3, ((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF));
                        tma_3d_gmem2smem_cta2(smem_qc_addr + q_stage_1 * 16384, (&QC8), 0, q_row_cta, bh_q_3, ((q_full_addr + (q_stage_1) * 8) & 0xFEFFFFFF));
                    }
                    q_stage_1 += 1;
                    if (q_stage_1 == 2) { q_stage_1 = 0; _phase_q_empty ^= 1; }
                    int lag = ((num_blocks_3 > 1) ? 2 : 1);
                    int k_tx_bytes = 16384;
                    int v_tx_bytes = 8192;
                    #pragma unroll 1
                    for (int s = 0; s < num_blocks_3 + lag; s++) {
                        mbarrier_wait_cluster_hint(kv_empty_addr + (load_stage) * 8, _phase_kv_empty, 1000000);
                        if (elect_sync()) {
                            int nbytes = ((s < num_blocks_3) ? k_tx_bytes : 0) + ((s >= lag) ? v_tx_bytes : 0);
                            // TMA complete_tx publishes the payload. This arrival only counts bytes.
                            asm volatile(
                                "mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(nbytes)) : "memory");
                            if (s < num_blocks_3) {
                                int k_row_cta_0 = s * 256 + cta_rank * 64;
                                tma_3d_gmem2smem_cta2(smem_k0_addr + load_stage * 24576, (&K8), 0, k_row_cta_0, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_kc0_addr + load_stage * 24576, (&KC8), 0, k_row_cta_0, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                int k_row_cta_1 = s * 256 + 128 + cta_rank * 64;
                                tma_3d_gmem2smem_cta2(smem_k1_addr + load_stage * 24576, (&K8), 0, k_row_cta_1, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                tma_3d_gmem2smem_cta2(smem_kc1_addr + load_stage * 24576, (&KC8), 0, k_row_cta_1, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                            }
                            if (s >= lag) {
                                int v_row_0 = (s - lag) * 256;
                                tma_3d_gmem2smem_cta2(smem_v0_addr + load_stage * 24576, (&V8), cta_rank * 32, v_row_0, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                                int v_row_1 = (s - lag) * 256 + 128;
                                tma_3d_gmem2smem_cta2(smem_v1_addr + load_stage * 24576, (&V8), cta_rank * 32, v_row_1, bh_kv_3, ((kv_full_addr + (load_stage) * 8) & 0xFEFFFFFF));
                            }
                        }
                        load_stage += 1;
                        if (load_stage == 5) { load_stage = 0; _phase_kv_empty ^= 1; }
                    }
                }
                if (cta_rank == 0) {
                    mbarrier_wait_cluster_hint(work_empty_addr + (work_stage_3) * 8, _phase_work_empty, 10000000);
                    if (lane < 2) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [remAddr32], %2;\n\t"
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
                mbarrier_wait_cluster(work_full_addr + (work_stage_3) * 8, _phase_work_full_3);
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
                    "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (work_stage_3) * 8), "r"(0) : "memory");
                work_stage_3 += 1;
                if (work_stage_3 == 2) { work_stage_3 = 0; _phase_work_empty ^= 1; _phase_work_full_3 ^= 1; }
                if (clc_valid_3 == 0) {
                    break;
                }
                bx_3 = clc_x_3;
            }
            // Each MMA warp multicasts an asynchronous release to both CTAs.
            // Drain every local stage before the cluster exits. Slots before the
            // next write cursor have already advanced to the opposite parity.
            #pragma unroll 1
            for (unsigned int s = 0; s < 2; ++s) {
                mbarrier_wait_cluster_hint(q_empty_addr + s * 8, _phase_q_empty ^ (s < q_stage_1), 1000000);
            }
            #pragma unroll 1
            for (unsigned int s = 0; s < 5; ++s) {
                mbarrier_wait_cluster_hint(kv_empty_addr + s * 8, _phase_kv_empty ^ (s < load_stage), 1000000);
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
                            mbarrier_wait_cluster_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_cluster_hint(s_empty_addr + 8, _phase_s_empty_1, 1000000);
                            _phase_s_empty_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_2 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1024);
                            int b_lo_3 = make_warp_uniform((((smem_k1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 1536);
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
                    :: "r"(a_lo_2), "r"(b_lo_3), "r"(tmem_scores_1), "r"(0) : "memory");
                            int ac_lo_2 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1024);
                            int bc_lo_2 = make_warp_uniform((((smem_kc1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 1536);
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
                            if (k_stage_1 == 5) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                        #pragma unroll 1
                        for (int n_iter_4 = 0; n_iter_4 < num_blocks_4 - 2; n_iter_4++) {
                            mbarrier_wait_cluster_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_cluster_hint(p_full_addr + 8, _phase_p_full_1, 1000000);
                            _phase_p_full_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_4 = ((((smem_v1_addr) >> 4) & 0x3FFF) | 0x1000000) + (k_stage_1) * 1536;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0xC0004010;\n\t"
                    "mov.b32 id, 269549584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(b_lo_4), "r"(tmem_probs_1), "r"(((n_iter_4 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr + 8, (uint16_t)(3));
                            mbarrier_wait_cluster_hint(s_empty_addr + 8, _phase_s_empty_1, 1000000);
                            _phase_s_empty_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int a_lo_3 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1024);
                            int b_lo_1_1 = make_warp_uniform((((smem_k1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 1536);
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
                    :: "r"(a_lo_3), "r"(b_lo_1_1), "r"(tmem_scores_1), "r"(0) : "memory");
                            int ac_lo_3 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (q_stage_2) * 1024);
                            int bc_lo_3 = make_warp_uniform((((smem_kc1_addr) >> 4) & 0x3FFF) + (k_stage_1) * 1536);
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
                            if (k_stage_1 == 5) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                        elect_commit_cg2_multicast(q_empty_addr + (q_stage_2) * 8, (uint16_t)(3));
                        q_stage_2 += 1;
                        if (q_stage_2 == 2) { q_stage_2 = 0; _phase_q_full_1 ^= 1; }
                        #pragma unroll 1
                        for (int tail_iter_1 = 0; tail_iter_1 < lead_1; tail_iter_1++) {
                            mbarrier_wait_cluster_hint(kv_full_addr + (k_stage_1) * 8, _phase_kv_full_1, 1000000);
                            mbarrier_wait_cluster_hint(p_full_addr + 8, _phase_p_full_1, 1000000);
                            _phase_p_full_1 ^= 1;
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int b_lo_5 = ((((smem_v1_addr) >> 4) & 0x3FFF) | 0x1000000) + (k_stage_1) * 1536;
                            asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 dhi, blo, ta, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 db;\n\t"
                    "elect.sync _|leader, 0xFFFFFFFF;\n\t"
                    "setp.ne.b32 p0, %3, 0;\n\t"
                    "setp.ne.b32 p1, 1, 0;\n\t"
                    "mov.b32 m0, 0; mov.b32 m1, 0; mov.b32 m2, 0; mov.b32 m3, 0;\n\tmov.b32 m4, 0; mov.b32 m5, 0; mov.b32 m6, 0; mov.b32 m7, 0;\n\t"
                    "mov.b32 dhi, 0xC0004010;\n\t"
                    "mov.b32 id, 269549584;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 64;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], [ta], db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(b_lo_5), "r"(tmem_probs_1), "r"(((((num_blocks_4 - lead_1 + tail_iter_1 == 0) ? 1 : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(pv_done_addr + 8, (uint16_t)(3));
                            pv_gen_1 += 1;
                            elect_commit_cg2_multicast(kv_empty_addr + (k_stage_1) * 8, (uint16_t)(3));
                            k_stage_1 += 1;
                            if (k_stage_1 == 5) { k_stage_1 = 0; _phase_kv_full_1 ^= 1; }
                        }
                    }
                    mbarrier_wait_cluster(work_full_addr + (work_stage_4) * 8, _phase_work_full_4);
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
                        "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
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
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
