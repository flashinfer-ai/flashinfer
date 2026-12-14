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

__device__ __forceinline__ void mbarrier_wait_token(int mbar_addr, int phase, uint32_t token) {
    if (token == 0) {
        mbarrier_wait(mbar_addr, phase);
    }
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

__device__ __forceinline__ float2 add_f32x2_rn_noftz(float2 a, float2 b) {
    float2 r;
    asm("add.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
    return r;
}

__device__ __forceinline__ float2 fma_f32x2_rn_ftz(float2 a, float2 b, float2 c) {
    float2 r;
    asm("fma.rn.ftz.f32x2 %0, %1, %2, %3;"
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


__device__ __forceinline__ void tma_4d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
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

__global__ __launch_bounds__(384, LAUNCH_MIN_BLOCKS) __cluster_dims__(2,1,1) void
kernel_cake_trtllm_mla_blackwell_c5ad7b615951adb801f7(const __grid_constant__ CUtensorMap tmap_q, const __grid_constant__ CUtensorMap tmap_k, const __grid_constant__ CUtensorMap tmap_v, __nv_bfloat16* __restrict__ O, int* __restrict__ seq_lens_kv, int* __restrict__ page_table, float* __restrict__ sinks, float softmax_scale_log2, float bmm2_scale, int total_work_items, int value_split_count, int max_pages_per_seq, int enable_sink, int* __restrict__ work_order)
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

    const int mbar_base = smem + 230432;
    #define q_full_addr (mbar_base + 0)
    #define q_empty_addr (mbar_base + 8)
    #define kv_full_addr (mbar_base + 16)
    #define kv_empty_addr (mbar_base + 136)
    #define s_full_addr (mbar_base + 256)
    #define s_empty_addr (mbar_base + 272)
    #define p_full_addr (mbar_base + 288)
    #define p_empty_addr (mbar_base + 304)
    #define o_empty_addr (mbar_base + 320)
    #define stats_addr (mbar_base + 328)
    #define stats_empty_addr (mbar_base + 344)
    #define o_full_addr (mbar_base + 360)
    #define tmem_scrubbed_addr (mbar_base + 368)
    #define tmem_dealloc_peer_addr (mbar_base + 376)
    #define work_full_addr (mbar_base + 384)
    #define work_empty_addr (mbar_base + 400)
    #define throttle_full_addr (mbar_base + 416)
    #define throttle_empty_addr (mbar_base + 432)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    __nv_bfloat16* smem_q = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    const int smem_q_addr = smem + 0;
    __nv_bfloat16* smem_kv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 73728);
    const int smem_kv_addr = smem + 73728;
    __nv_bfloat16* smem_vhalf = reinterpret_cast<__nv_bfloat16*>(smem_raw + 73728);
    const int smem_vhalf_addr = smem + 73728;
    __nv_bfloat16* smem_vquarter = reinterpret_cast<__nv_bfloat16*>(smem_raw + 73728);
    const int smem_vquarter_addr = smem + 73728;
    __nv_bfloat16* smem_p = reinterpret_cast<__nv_bfloat16*>(smem_raw + 196608);
    const int smem_p_addr = smem + 196608;
    float* smem_softmax_exchange = reinterpret_cast<float*>(smem_raw + 229376);
    const int smem_softmax_exchange_addr = smem + 229376;
    float* smem_epilogue_exchange = reinterpret_cast<float*>(smem_raw + 229888);
    const int smem_epilogue_exchange_addr = smem + 229888;
    unsigned int* work_response = reinterpret_cast<unsigned int*>(smem_raw + 230400);
    const int work_response_addr = smem + 230400;

    // Mbarrier init (56 barriers at smem_raw[230432..230880))

    if (warp == 0) {
        // q_full: 1 barriers, init_count=1
        // q_empty: 1 barriers, init_count=1
        // --- pipeline 'kv_pipe' ---
        // kv_full: 15 barriers, init_count=1
        // kv_empty: 15 barriers, init_count=1
        // s_full: 2 barriers, init_count=1
        // s_empty: 2 barriers, init_count=256
        // p_full: 2 barriers, init_count=256
        // p_empty: 2 barriers, init_count=1
        // o_empty: 1 barriers, init_count=256
        // stats: 2 barriers, init_count=128
        // stats_empty: 2 barriers, init_count=128
        // o_full: 1 barriers, init_count=1
        // tmem_scrubbed: 1 barriers, init_count=256
        // tmem_dealloc_peer: 1 barriers, init_count=32
        // --- pipeline 'work_pipe' ---
        // work_full: 2 barriers, init_count=1
        // work_empty: 2 barriers, init_count=704
        // --- pipeline 'throttle_pipe' ---
        // throttle_full: 2 barriers, init_count=32
        // throttle_empty: 2 barriers, init_count=32
        // Warp-cooperative initialization in physical record order.
        mbarrier_init(smem + 230432 + lane * 8, 1);
        uint32_t _mbarrier_init_count_0_32 = 32;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(20), "r"((uint32_t)(704)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(18), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(16), "r"((uint32_t)(32)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(15), "r"((uint32_t)(256)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(14), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(13), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(9), "r"((uint32_t)(256)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(8), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(6), "r"((uint32_t)(256)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(2), "r"((uint32_t)(1)));
        if (lane < 24) {
            mbarrier_init(smem + 230688 + lane * 8, _mbarrier_init_count_0_32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }

    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 230880);
    if (warp == 0) {
        int _tmem_hold = smem + 230880;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    if (warp <= 11) {
        asm volatile("barrier.sync.aligned %0, %1;" :: "r"(0), "r"(384) : "memory");
    }
    const unsigned int taddr = (warp <= 11) ? tmem_addr_storage[0] : 0;
    const unsigned int tmem_tmem_scratch = taddr;

    // Kernel post-init ops
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 80;");
    }

    // ---- Role: softmax_wg ----
    if (warp == 9) {
        { // softmax_wg_main
            const int wg2_dummy = 0;
            unsigned int load_kv_stage = 0;
            unsigned int load_kv_token = 0;
            unsigned int load_work_idx = blockIdx.z * value_split_count + blockIdx.x / 2;
            unsigned int load_work_stage = 0;
            unsigned int load_throttle_stage = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            int drp_last_slot = ((max_pages_per_seq > 0) ? max_pages_per_seq - 1 : 0);
            int* drp_table = ((max_pages_per_seq > 0) ? (page_table) : (seq_lens_kv));
            unsigned int _phase_throttle_empty = 1;
            unsigned int _phase_q_empty_0 = 1;
            unsigned int _phase_kv_empty = 1;
            unsigned int _phase_work_full = 0;
            #pragma unroll 1
            for (unsigned int work_idx = 0; work_idx < total_work_items; work_idx++) {
                unsigned int load_ordered_work_idx = load_work_idx;
                int load_ordered_len = -1;
                if ((unsigned long long)work_order != 0ull) {
                    if (total_work_items > 74) {
                        if (total_work_items <= 1024) {
                            load_ordered_work_idx = (unsigned int)work_order[(int)load_work_idx];
                            load_ordered_len = work_order[1024 + (int)load_work_idx];
                        }
                    }
                }
                if (cta_rank == 0) {
                    mbarrier_wait(throttle_empty_addr + (load_throttle_stage) * 8, _phase_throttle_empty);
                    mbarrier_arrive(throttle_full_addr + (load_throttle_stage) * 8);
                    load_throttle_stage += 1;
                    if (load_throttle_stage == 2) { load_throttle_stage = 0; _phase_throttle_empty ^= 1; }
                }
                int batch_idx = load_ordered_work_idx;
                int value_split = 0;
                int drp_request = 0;
                int seqlen_kv_b = load_ordered_len;
                drp_request = (int)((unsigned int)batch_idx / (unsigned int)value_split_count);
                if (seqlen_kv_b < 0) {
                    seqlen_kv_b = seq_lens_kv[drp_request] - value_split_count + (int)((unsigned int)batch_idx % (unsigned int)value_split_count) + 1;
                }
                int _max_0 = ((seqlen_kv_b) > (0) ? (seqlen_kv_b) : (0));
                seqlen_kv_b = _max_0;
                int _min_1 = ((seqlen_kv_b) < (max_pages_per_seq * 32) ? (seqlen_kv_b) : (max_pages_per_seq * 32));
                seqlen_kv_b = _min_1;
                int total_kv_tiles = (seqlen_kv_b + 128 - 1) / 128;
                int start_tile = 0;
                int num_kv_tiles = ((total_kv_tiles) > (1) ? (total_kv_tiles) : (1));
                int pt_base = drp_request * max_pages_per_seq;
                int q_row_global = batch_idx * 128 + cta_rank * 64;
                mbarrier_wait(q_empty_addr, _phase_q_empty_0);
                _phase_q_empty_0 ^= 1;
                asm volatile("griddepcontrol.wait;" ::: "memory");
                if (cta_rank == 0) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((q_full_addr) & 0xFEFFFFFF), "r"((uint32_t)(147456)) : "memory");
                    }
                }
                if (elect_sync()) {
                    #pragma unroll
                    for (int s = 0; s < 9; s++) {
                        int q_dst = smem_q_addr + (unsigned int)(s * 8192);
                        tma_3d_gmem2smem_cta2(q_dst, (&tmap_q), 0, q_row_global, s, ((q_full_addr) & 0xFEFFFFFF));
                    }
                }
                int k0_page_base = pt_base + 4 * start_tile + 2 * cta_rank;
                int pg_k00 = 0;
                int pg_k01 = 0;
                int drp_k0_limit = ((seqlen_kv_b <= 128) ? drp_last_slot : 2147483647);
                int _min_2 = ((k0_page_base - pt_base) < (drp_k0_limit) ? (k0_page_base - pt_base) : (drp_k0_limit));
                pg_k00 = drp_table[pt_base + _min_2];
                int _min_3 = ((k0_page_base + 1 - pt_base) < (drp_k0_limit) ? (k0_page_base + 1 - pt_base) : (drp_k0_limit));
                pg_k01 = drp_table[pt_base + _min_3];
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    int dst = 0;
                    uint32_t _mbar_token_0 = mbarrier_try_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                    load_kv_token = _mbar_token_0;
                    dst = smem_kv_addr + load_kv_stage * 8192;
                    mbarrier_wait_token(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty, load_kv_token);
                    if (cta_rank == 0) {
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        }
                    }
                    if (elect_sync()) {
                        tma_4d_gmem2smem_cta2(dst, (&tmap_k), 0, 0, n, pg_k00, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        tma_4d_gmem2smem_cta2(dst + 4096, (&tmap_k), 0, 0, n, pg_k01, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                    }
                    load_kv_stage += 1;
                    if (load_kv_stage == 15) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                }
                int dst_r = 0;
                uint32_t _mbar_token_1 = mbarrier_try_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                load_kv_token = _mbar_token_1;
                dst_r = smem_kv_addr + load_kv_stage * 8192;
                mbarrier_wait_token(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty, load_kv_token);
                if (cta_rank == 0) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                    }
                }
                if (elect_sync()) {
                    tma_4d_gmem2smem_cta2(dst_r, (&tmap_k), 0, 0, 8, pg_k00, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                    tma_4d_gmem2smem_cta2(dst_r + 4096, (&tmap_k), 0, 0, 8, pg_k01, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                }
                load_kv_stage += 1;
                if (load_kv_stage == 15) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                #pragma unroll 1
                for (int tile = 1; tile < num_kv_tiles; tile++) {
                    int abs_tile_k = start_tile + tile;
                    int k_page_base = pt_base + 4 * abs_tile_k + 2 * cta_rank;
                    int pg_k0 = 0;
                    int pg_k1 = 0;
                    int drp_k_limit = ((tile == num_kv_tiles - 1) ? drp_last_slot : 2147483647);
                    int _min_4 = ((k_page_base - pt_base) < (drp_k_limit) ? (k_page_base - pt_base) : (drp_k_limit));
                    pg_k0 = drp_table[pt_base + _min_4];
                    int _min_5 = ((k_page_base + 1 - pt_base) < (drp_k_limit) ? (k_page_base + 1 - pt_base) : (drp_k_limit));
                    pg_k1 = drp_table[pt_base + _min_5];
                    #pragma unroll
                    for (int n_1 = 0; n_1 < 8; n_1++) {
                        int dst_k = 0;
                        uint32_t _mbar_token_2 = mbarrier_try_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                        load_kv_token = _mbar_token_2;
                        dst_k = smem_kv_addr + load_kv_stage * 8192;
                        mbarrier_wait_token(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty, load_kv_token);
                        if (cta_rank == 0) {
                            if (elect_sync()) {
                                asm volatile(
                                    "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                    :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                            }
                        }
                        if (elect_sync()) {
                            tma_4d_gmem2smem_cta2(dst_k, (&tmap_k), 0, 0, n_1, pg_k0, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                            tma_4d_gmem2smem_cta2(dst_k + 4096, (&tmap_k), 0, 0, n_1, pg_k1, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        }
                        load_kv_stage += 1;
                        if (load_kv_stage == 15) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                    }
                    int dst_kr = 0;
                    uint32_t _mbar_token_3 = mbarrier_try_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                    load_kv_token = _mbar_token_3;
                    dst_kr = smem_kv_addr + load_kv_stage * 8192;
                    mbarrier_wait_token(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty, load_kv_token);
                    if (cta_rank == 0) {
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        }
                    }
                    if (elect_sync()) {
                        tma_4d_gmem2smem_cta2(dst_kr, (&tmap_k), 0, 0, 8, pg_k0, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        tma_4d_gmem2smem_cta2(dst_kr + 4096, (&tmap_k), 0, 0, 8, pg_k1, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                    }
                    load_kv_stage += 1;
                    if (load_kv_stage == 15) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                    int abs_tile_v = start_tile + tile - 1;
                    #pragma unroll
                    for (int ps = 0; ps < 4; ps++) {
                        int pg_v = drp_table[pt_base + 4 * abs_tile_v + ps];
                        #pragma unroll
                        for (int acc_stage = 0; acc_stage < 2; acc_stage++) {
                            int v_group_half = 0;
                            int dst_vhalf = 0;
                            uint32_t _mbar_token_4 = mbarrier_try_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                            load_kv_token = _mbar_token_4;
                            v_group_half = acc_stage * 4 + cta_rank * 2;
                            dst_vhalf = smem_vhalf_addr + load_kv_stage * 8192;
                            mbarrier_wait_token(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty, load_kv_token);
                            if (cta_rank == 0) {
                                if (elect_sync()) {
                                    asm volatile(
                                        "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                        :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                                }
                            }
                            if (elect_sync()) {
                                tma_4d_gmem2smem_cta2(dst_vhalf, (&tmap_v), 0, 0, v_group_half, pg_v, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                                tma_4d_gmem2smem_cta2(dst_vhalf + 4096, (&tmap_v), 0, 0, v_group_half + 1, pg_v, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                            }
                            load_kv_stage += 1;
                            if (load_kv_stage == 15) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                        }
                    }
                }
                int abs_tile_last = start_tile + num_kv_tiles - 1;
                #pragma unroll
                for (int ps_1 = 0; ps_1 < 4; ps_1++) {
                    int _min_6 = ((pt_base + 4 * abs_tile_last + ps_1 - pt_base) < (drp_last_slot) ? (pt_base + 4 * abs_tile_last + ps_1 - pt_base) : (drp_last_slot));
                    int pg_v_last = drp_table[pt_base + _min_6];
                    #pragma unroll
                    for (int acc_stage_1 = 0; acc_stage_1 < 2; acc_stage_1++) {
                        int v_group_half_last = 0;
                        int dst_vhalf_last = 0;
                        uint32_t _mbar_token_5 = mbarrier_try_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                        load_kv_token = _mbar_token_5;
                        v_group_half_last = acc_stage_1 * 4 + cta_rank * 2;
                        dst_vhalf_last = smem_vhalf_addr + load_kv_stage * 8192;
                        mbarrier_wait_token(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty, load_kv_token);
                        if (cta_rank == 0) {
                            if (elect_sync()) {
                                asm volatile(
                                    "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                    :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                            }
                        }
                        if (elect_sync()) {
                            tma_4d_gmem2smem_cta2(dst_vhalf_last, (&tmap_v), 0, 0, v_group_half_last, pg_v_last, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                            tma_4d_gmem2smem_cta2(dst_vhalf_last + 4096, (&tmap_v), 0, 0, v_group_half_last + 1, pg_v_last, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        }
                        load_kv_stage += 1;
                        if (load_kv_stage == 15) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                    }
                }
                mbarrier_wait(work_full_addr + (load_work_stage) * 8, _phase_work_full);
                uint32_t clc_valid = 0;
                uint32_t clc_ctaid_x;
                uint32_t clc_ctaid_y;
                uint32_t clc_ctaid_z;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(clc_ctaid_x), "=r"(clc_ctaid_y), "=r"(clc_ctaid_z), "=r"(clc_valid)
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
                if (load_work_stage == 2) { load_work_stage = 0; _phase_work_full ^= 1; }
                unsigned int load_work_valid = clc_valid;
                if (load_work_valid == 0) {
                    break;
                }
                load_work_idx = clc_ctaid_z * (unsigned int)value_split_count + clc_ctaid_x / 2;
            }
            mbarrier_wait(q_empty_addr, _phase_q_empty_0);
            _phase_q_empty_0 ^= 1;
        }
    // ---- Role: correction_wg ----
    } else if (warp == 11) {
        { // correction_wg_main
            const int wg2_dummy_1 = 0;
            unsigned int empty1_work_idx = blockIdx.z * value_split_count + blockIdx.x / 2;
            unsigned int empty1_work_stage = 0;
            unsigned int _phase_work_full_1 = 0;
            #pragma unroll 1
            for (unsigned int _work_iter = 0; _work_iter < total_work_items; _work_iter++) {
                mbarrier_wait(work_full_addr + (empty1_work_stage) * 8, _phase_work_full_1);
                uint32_t _clc_valid_5 = 0;
                uint32_t _clc_ctaid_x_5;
                uint32_t _clc_ctaid_y_5;
                uint32_t _clc_ctaid_z_5;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(_clc_ctaid_x_5), "=r"(_clc_ctaid_y_5), "=r"(_clc_ctaid_z_5), "=r"(_clc_valid_5)
                    : "r"(work_response_addr + empty1_work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(work_empty_addr + (empty1_work_stage) * 8), "r"(0) : "memory");
                empty1_work_stage += 1;
                if (empty1_work_stage == 2) { empty1_work_stage = 0; _phase_work_full_1 ^= 1; }
                unsigned int empty1_work_valid = _clc_valid_5;
                if (empty1_work_valid == 0) {
                    break;
                }
                empty1_work_idx = _clc_ctaid_z_5 * (unsigned int)value_split_count + _clc_ctaid_x_5 / 2;
            }
        }
    // ---- Role: mma_warp ----
    } else if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 208;");
        { // mma_warp_main
            const int wg_dummy_inc = 0;
            const int tmem_row_base = warp % 2 * 32;
            const int n_half = warp % 4 / 2;
            const int my_row = tmem_row_base + lane;
            const int exchange_idx = n_half * 64 + my_row;
            const int quarter_lane = warp % 4 * 32;
            int softmax_tile_cursor = 0;
            unsigned int softmax_work_idx = blockIdx.z * value_split_count + blockIdx.x / 2;
            unsigned int softmax_work_stage = 0;
            unsigned int softmax_stats_epoch = 0;
            alignas(8) float seed_zero[4];
            #pragma unroll
            for (int seed_i = 0; seed_i < 4; seed_i++) {
                seed_zero[seed_i] = 0.0f;
            }
            #pragma unroll
            for (int seed_col = 0; seed_col < 512; seed_col += 4) {
                int seed_addr = taddr + (unsigned int)seed_col + (unsigned int)(quarter_lane << 16);
                tmem_st_x4_f32(seed_addr, seed_zero);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;");
            mbarrier_arrive(tmem_scrubbed_addr);
            int seed_peer_rank = cta_rank ^ 1;
            asm volatile(
                "{\n\t"
                ".reg .b32 remAddr32;\n\t"
                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                "}"
                :: "r"(tmem_scrubbed_addr), "r"(seed_peer_rank) : "memory");
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_work_full_2 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_1 = 0; work_idx_1 < total_work_items; work_idx_1++) {
                unsigned int softmax_ordered_work_idx = softmax_work_idx;
                int softmax_ordered_len = -1;
                if ((unsigned long long)work_order != 0ull) {
                    if (total_work_items > 74) {
                        if (total_work_items <= 1024) {
                            softmax_ordered_work_idx = (unsigned int)work_order[(int)softmax_work_idx];
                            softmax_ordered_len = work_order[1024 + (int)softmax_work_idx];
                        }
                    }
                }
                int batch_idx_1 = softmax_ordered_work_idx;
                int drp_request_1 = 0;
                int seqlen_kv_b_1 = softmax_ordered_len;
                drp_request_1 = (int)((unsigned int)batch_idx_1 / (unsigned int)value_split_count);
                if (seqlen_kv_b_1 < 0) {
                    seqlen_kv_b_1 = seq_lens_kv[drp_request_1] - value_split_count + (int)((unsigned int)batch_idx_1 % (unsigned int)value_split_count) + 1;
                }
                int _max_0_1 = ((seqlen_kv_b_1) > (0) ? (seqlen_kv_b_1) : (0));
                seqlen_kv_b_1 = _max_0_1;
                int _min_1_1 = ((seqlen_kv_b_1) < (max_pages_per_seq * 32) ? (seqlen_kv_b_1) : (max_pages_per_seq * 32));
                seqlen_kv_b_1 = _min_1_1;
                int total_kv_tiles_1 = (seqlen_kv_b_1 + 128 - 1) / 128;
                int start_tile_1 = 0;
                int num_kv_tiles_1 = ((total_kv_tiles_1) > (1) ? (total_kv_tiles_1) : (1));
                float row_max_val = -CUDART_INF_F;
                float row_sum_val = 0.0f;
                asm volatile("griddepcontrol.wait;" ::: "memory");
                asm volatile("griddepcontrol.wait;" ::: "memory");
                #pragma unroll 1
                for (int tile_1 = 0; tile_1 < num_kv_tiles_1; tile_1++) {
                    int phase = (softmax_tile_cursor + tile_1) % 2;
                    int _stage_s_full = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                    int _parity_s_full = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2);
                    uint32_t _mbar_token_10 = mbarrier_try_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                    int s_off = ((phase != 0) ? 64 : 0);
                    int s_base = taddr + (unsigned int)s_off + (unsigned int)(quarter_lane << 16);
                    int abs_tile = start_tile_1 + tile_1;
                    bool all_tiles_are_complete_k = seqlen_kv_b_1 % 128 == 0;
                    int tile_end_k = (abs_tile + 1) * 128;
                    bool is_full_tile_k = tile_end_k < seqlen_kv_b_1;
                    bool score_tile_full = all_tiles_are_complete_k || is_full_tile_k;
                    alignas(8) float sv[64];
                    float tile_max = -CUDART_INF_F;
                    float new_max = -CUDART_INF_F;
                    if (!score_tile_full) {
                        int _stage_s_full_1 = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                        int _parity_s_full_1 = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2);
                        mbarrier_wait_token(s_full_addr + (_stage_s_full_1) * 8, _parity_s_full_1, _mbar_token_10);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                            : "r"(s_base));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
                            : "r"(s_base + 32));
                        int tail_valid = seqlen_kv_b_1 - abs_tile * 128 - n_half * 64;
                        uint32_t _thresh_mask_2;
                        {
                            int _lim_3 = tail_valid;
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
                        if (!(_thresh_mask_2 & (1u << 0))) sv[0] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 1))) sv[1] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 2))) sv[2] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 3))) sv[3] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 4))) sv[4] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 5))) sv[5] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 6))) sv[6] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 7))) sv[7] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 8))) sv[8] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 9))) sv[9] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 10))) sv[10] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 11))) sv[11] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 12))) sv[12] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 13))) sv[13] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 14))) sv[14] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 15))) sv[15] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 16))) sv[16] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 17))) sv[17] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 18))) sv[18] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 19))) sv[19] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 20))) sv[20] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 21))) sv[21] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 22))) sv[22] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 23))) sv[23] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 24))) sv[24] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 25))) sv[25] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 26))) sv[26] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 27))) sv[27] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 28))) sv[28] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 29))) sv[29] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 30))) sv[30] = -CUDART_INF_F;
                        if (!(_thresh_mask_2 & (1u << 31))) sv[31] = -CUDART_INF_F;
                        uint32_t _thresh_mask_4;
                        {
                            int _lim_5 = tail_valid - 32;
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
                        if (!(_thresh_mask_4 & (1u << 0))) sv[32] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 1))) sv[33] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 2))) sv[34] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 3))) sv[35] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 4))) sv[36] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 5))) sv[37] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 6))) sv[38] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 7))) sv[39] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 8))) sv[40] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 9))) sv[41] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 10))) sv[42] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 11))) sv[43] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 12))) sv[44] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 13))) sv[45] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 14))) sv[46] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 15))) sv[47] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 16))) sv[48] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 17))) sv[49] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 18))) sv[50] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 19))) sv[51] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 20))) sv[52] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 21))) sv[53] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 22))) sv[54] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 23))) sv[55] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 24))) sv[56] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 25))) sv[57] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 26))) sv[58] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 27))) sv[59] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 28))) sv[60] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 29))) sv[61] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 30))) sv[62] = -CUDART_INF_F;
                        if (!(_thresh_mask_4 & (1u << 31))) sv[63] = -CUDART_INF_F;
                    } else {
                        int _stage_s_full_2 = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                        int _parity_s_full_2 = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2);
                        mbarrier_wait_token(s_full_addr + (_stage_s_full_2) * 8, _parity_s_full_2, _mbar_token_10);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                            : "r"(s_base));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
                            : "r"(s_base + 32));
                    }
                    float2 _reg_reduce_max2_7 = {-CUDART_INF_F, -CUDART_INF_F};
                    row_max_x32_accum(&sv[0], _reg_reduce_max2_7);
                    row_max_x32_accum(&sv[32], _reg_reduce_max2_7);
                    float _reg_array_reduce_6 = row_max_reduce(_reg_reduce_max2_7);
                    new_max = _reg_array_reduce_6;
                    new_max = max_noftz(new_max, row_max_val);
                    smem_softmax_exchange[exchange_idx] = new_max;
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    float _max_0_2;
                    asm("max.f32 %0, %1, %2;" : "=f"(_max_0_2) : "f"(new_max), "f"(smem_softmax_exchange[exchange_idx ^ 64]));
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    new_max = _max_0_2;
                    alignas(8) float exact_meta[4];
                    int exact_meta_addr = taddr + 384 + (unsigned int)(phase * 8) + (unsigned int)(n_half * 4) + (unsigned int)(quarter_lane << 16);
                    unsigned int _stage_stats_empty = softmax_stats_epoch % 2;
                    unsigned int _parity_stats_empty = softmax_stats_epoch / 2 % 2 ^ 1;
                    mbarrier_wait(stats_empty_addr + (_stage_stats_empty) * 8, _parity_stats_empty);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    exact_meta[0] = row_max_val;
                    exact_meta[1] = new_max;
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x2.b32"
                        " [%0], {%1, %2};"
                        :: "r"(exact_meta_addr), "f"(exact_meta[0]), "f"(exact_meta[1]));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(stats_addr + ((int)((unsigned int)(softmax_tile_cursor + tile_1) % 2)) * 8);
                    softmax_stats_epoch += 1;
                    new_max = new_max;
                    float no_correction = (((new_max - row_max_val) * softmax_scale_log2 <= 0.0f) ? 1.0f : 0.0f);
                    float delta = softmax_scale_log2 * (row_max_val - new_max);
                    float exp_delta = approx_exp2(delta);
                    float acc_scale = ((row_max_val > -CUDART_INF_F) ? exp_delta : 1.0f);
                    row_max_val = new_max;
                    float safe_max = ((new_max == -CUDART_INF_F) ? 0.0f : new_max);
                    float max_scaled = safe_max * softmax_scale_log2;
                    float2 scale_pair = make_float2(softmax_scale_log2, softmax_scale_log2);
                    float2 neg_max_pair = make_float2(-max_scaled, -max_scaled);
                    #pragma unroll
                    for (int i = 0; i < 64; i += 2) {
                        float2 score_pair = make_float2(sv[i], sv[i + 1]);
                        float2 affine_pair = fma_f32x2_rn_ftz(score_pair, scale_pair, neg_max_pair);
                        float _exp2_8 = approx_exp2(affine_pair.x);
                        sv[i] = _exp2_8;
                        float _exp2_9 = approx_exp2(affine_pair.y);
                        sv[i + 1] = _exp2_9;
                    }
                    float2 _reg_reduce_sum2_11 = make_float2(0.0f, 0.0f);
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[0], sv[1]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[2], sv[3]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[4], sv[5]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[6], sv[7]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[8], sv[9]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[10], sv[11]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[12], sv[13]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[14], sv[15]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[16], sv[17]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[18], sv[19]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[20], sv[21]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[22], sv[23]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[24], sv[25]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[26], sv[27]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[28], sv[29]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[30], sv[31]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[32], sv[33]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[34], sv[35]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[36], sv[37]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[38], sv[39]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[40], sv[41]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[42], sv[43]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[44], sv[45]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[46], sv[47]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[48], sv[49]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[50], sv[51]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[52], sv[53]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[54], sv[55]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[56], sv[57]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[58], sv[59]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[60], sv[61]));
                    _reg_reduce_sum2_11 = add_f32x2_rn_noftz(_reg_reduce_sum2_11, make_float2(sv[62], sv[63]));
                    float _reg_array_reduce_10 = _reg_reduce_sum2_11.x + _reg_reduce_sum2_11.y;
                    row_sum_val = __fmaf_rn(row_sum_val, acc_scale, _reg_array_reduce_10);
                    alignas(8) float meta[4];
                    int meta_addr = taddr + 384 + (unsigned int)(phase * 8) + (unsigned int)(n_half * 4) + (unsigned int)(quarter_lane << 16);
                    int _stage_p_empty = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                    int _parity_p_empty = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2) ^ 1;
                    mbarrier_wait(p_empty_addr + (_stage_p_empty) * 8, _parity_p_empty);
                    const int p_row = my_row;
                    alignas(8) unsigned int sv_bf16[32];
                    #pragma unroll
                    for (int _lp = 0; _lp < 32; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(sv[_lp*2 + 0], sv[_lp*2+1 + 0]));
                        sv_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int ps_local = 0; ps_local < 2; ps_local++) {
                        int ps_2 = n_half * 2 + ps_local;
                        int p_stage = phase * 4 + ps_2;
                        int p_base_smem = smem_p_addr + (unsigned int)(p_stage * 4096);
                        #pragma unroll
                        for (int vec = 0; vec < 4; vec++) {
                            int pv_off = ps_local * 16 + vec * 4;
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((p_base_smem + (p_row * 64 + vec * 16 ^ (p_row * 64 + vec * 16 >> 7 & 3) << 4))), "r"(sv_bf16[pv_off]), "r"(sv_bf16[pv_off + 1]), "r"(sv_bf16[pv_off + 2]), "r"(sv_bf16[pv_off + 3]) : "memory");
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(p_full_addr + ((int)((unsigned int)(softmax_tile_cursor + tile_1) % 2)) * 8), "r"(0) : "memory");
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(s_empty_addr + ((int)((unsigned int)(softmax_tile_cursor + tile_1) % 2)) * 8), "r"(0) : "memory");
                }
                unsigned int _stage_stats_empty_1 = softmax_stats_epoch % 2;
                unsigned int _parity_stats_empty_1 = softmax_stats_epoch / 2 % 2 ^ 1;
                mbarrier_wait(stats_empty_addr + (_stage_stats_empty_1) * 8, _parity_stats_empty_1);
                asm volatile("tcgen05.fence::after_thread_sync;");
                seed_zero[0] = row_sum_val;
                seed_zero[1] = row_max_val;
                asm volatile(
                    "tcgen05.st.sync.aligned.32x32b.x2.b32"
                    " [%0], {%1, %2};"
                    :: "r"(taddr + 384 + (unsigned int)(softmax_stats_epoch % 2 * 8) + (unsigned int)(n_half * 4) + (unsigned int)(quarter_lane << 16)), "f"(seed_zero[0]), "f"(seed_zero[1]));
                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(stats_addr + (softmax_stats_epoch % 2) * 8);
                softmax_stats_epoch += 1;
                unsigned int _stage_stats_empty_2 = softmax_stats_epoch % 2;
                unsigned int _parity_stats_empty_2 = softmax_stats_epoch / 2 % 2 ^ 1;
                mbarrier_wait(stats_empty_addr + (_stage_stats_empty_2) * 8, _parity_stats_empty_2);
                mbarrier_arrive(stats_addr + (softmax_stats_epoch % 2) * 8);
                softmax_stats_epoch += 1;
                softmax_tile_cursor += num_kv_tiles_1;
                mbarrier_wait(work_full_addr + (softmax_work_stage) * 8, _phase_work_full_2);
                uint32_t clc_valid_1 = 0;
                uint32_t clc_ctaid_x_1;
                uint32_t clc_ctaid_y_1;
                uint32_t clc_ctaid_z_1;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(clc_ctaid_x_1), "=r"(clc_ctaid_y_1), "=r"(clc_ctaid_z_1), "=r"(clc_valid_1)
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
                if (softmax_work_stage == 2) { softmax_work_stage = 0; _phase_work_full_2 ^= 1; }
                unsigned int softmax_work_valid = clc_valid_1;
                if (softmax_work_valid == 0) {
                    break;
                }
                softmax_work_idx = clc_ctaid_z_1 * (unsigned int)value_split_count + clc_ctaid_x_1 / 2;
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        }
    // ---- Role: load_warp ----
    } else if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
        { // load_warp_main
            const int wg_dummy_inc_1 = 0;
            const int tmem_row_base_1 = warp % 2 * 32;
            const int n_half_1 = warp % 4 / 2;
            const int my_row_1 = tmem_row_base_1 + lane;
            const int corr_row = warp % 4 * 32 << 16;
            int correction_tile_cursor = 0;
            unsigned int correction_work_idx = blockIdx.z * value_split_count + blockIdx.x / 2;
            unsigned int correction_work_stage = 0;
            int correction_epoch_shift = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_o_full_0 = 0;
            unsigned int _phase_work_full_3 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_2 = 0; work_idx_2 < total_work_items; work_idx_2++) {
                unsigned int correction_ordered_work_idx = correction_work_idx;
                int correction_ordered_len = -1;
                if ((unsigned long long)work_order != 0ull) {
                    if (total_work_items > 74) {
                        if (total_work_items <= 1024) {
                            correction_ordered_work_idx = (unsigned int)work_order[(int)correction_work_idx];
                            correction_ordered_len = work_order[1024 + (int)correction_work_idx];
                        }
                    }
                }
                int batch_idx_2 = correction_ordered_work_idx;
                int value_split_1 = 0;
                int drp_request_2 = 0;
                int seqlen_kv_b_2 = correction_ordered_len;
                drp_request_2 = (int)((unsigned int)batch_idx_2 / (unsigned int)value_split_count);
                if (seqlen_kv_b_2 < 0) {
                    seqlen_kv_b_2 = seq_lens_kv[drp_request_2] - value_split_count + (int)((unsigned int)batch_idx_2 % (unsigned int)value_split_count) + 1;
                }
                int _max_0_3 = ((seqlen_kv_b_2) > (0) ? (seqlen_kv_b_2) : (0));
                seqlen_kv_b_2 = _max_0_3;
                int _min_1_2 = ((seqlen_kv_b_2) < (max_pages_per_seq * 32) ? (seqlen_kv_b_2) : (max_pages_per_seq * 32));
                seqlen_kv_b_2 = _min_1_2;
                int total_kv_tiles_2 = (seqlen_kv_b_2 + 128 - 1) / 128;
                int start_tile_2 = 0;
                int num_kv_tiles_2 = ((total_kv_tiles_2) > (1) ? (total_kv_tiles_2) : (1));
                float final_sum_val = 0.0f;
                float final_max_val = -CUDART_INF_F;
                asm volatile("griddepcontrol.wait;" ::: "memory");
                int _stage_stats = (int)((unsigned int)(correction_tile_cursor + correction_epoch_shift) % 2);
                int _parity_stats = (int)((unsigned int)(correction_tile_cursor + correction_epoch_shift) / 2 % 2);
                mbarrier_wait(stats_addr + (_stage_stats) * 8, _parity_stats);
                mbarrier_arrive(stats_empty_addr + ((int)((unsigned int)(correction_tile_cursor + correction_epoch_shift) % 2)) * 8);
                #pragma unroll 1
                for (int tile_2 = 1; tile_2 < num_kv_tiles_2; tile_2++) {
                    int phase_1 = correction_tile_cursor + tile_2 & 1;
                    int _stage_stats_1 = (int)((unsigned int)(correction_tile_cursor + tile_2 + correction_epoch_shift) % 2);
                    int _parity_stats_1 = (int)((unsigned int)(correction_tile_cursor + tile_2 + correction_epoch_shift) / 2 % 2);
                    mbarrier_wait(stats_addr + (_stage_stats_1) * 8, _parity_stats_1);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int meta_addr_1 = taddr + 384 + (unsigned int)(phase_1 * 8) + (unsigned int)(n_half_1 * 4) + (unsigned int)corr_row;
                    alignas(8) float tmem_load[2];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x2.b32"
                        " {%0, %1}, [%2];"
                        : "=f"(tmem_load[0]), "=f"(tmem_load[1])
                        : "r"(meta_addr_1));
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    final_sum_val = final_sum_val;
                    final_max_val = final_max_val;
                    float acc_scale_1 = approx_exp2(softmax_scale_log2 * (tmem_load[0] - tmem_load[1]));
                    float no_correction_1 = 0.0f;
                    mbarrier_wait(o_full_addr, _phase_o_full_0);
                    _phase_o_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int skip_correction = __all_sync(0xFFFFFFFF, tmem_load[1] <= tmem_load[0]);
                    if (skip_correction == 0) {
                        #pragma unroll
                        for (int acc_stage_2 = 0; acc_stage_2 < 2; acc_stage_2++) {
                            #pragma unroll
                            for (int vs_local = 0; vs_local < 2; vs_local++) {
                                int o_base = taddr + 128 + (unsigned int)(acc_stage_2 * 128) + (unsigned int)(vs_local * 64) + (unsigned int)corr_row;
                                alignas(8) float _tmem_load_1[16];
                                tmem_ld_x16(&_tmem_load_1[0], o_base);
                                alignas(8) float _tmem_load_2[16];
                                tmem_ld_x16(&_tmem_load_2[0], o_base + 16);
                                alignas(8) float _tmem_load_3[16];
                                tmem_ld_x16(&_tmem_load_3[0], o_base + 32);
                                alignas(8) float _tmem_load_4[16];
                                tmem_ld_x16(&_tmem_load_4[0], o_base + 48);
                                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                const float2 _scale2_2 = {acc_scale_1, acc_scale_1};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_1)[_ls], _scale2_2);
                                tmem_st_x16_f32(o_base, _tmem_load_1);
                                const float2 _scale2_3 = {acc_scale_1, acc_scale_1};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_2)[_ls], _scale2_3);
                                tmem_st_x16_f32(o_base + 16, _tmem_load_2);
                                const float2 _scale2_4 = {acc_scale_1, acc_scale_1};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_3)[_ls], _scale2_4);
                                tmem_st_x16_f32(o_base + 32, _tmem_load_3);
                                const float2 _scale2_5 = {acc_scale_1, acc_scale_1};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_4)[_ls], _scale2_5);
                                tmem_st_x16_f32(o_base + 48, _tmem_load_4);
                            }
                        }
                    }
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(o_empty_addr), "r"(0) : "memory");
                    mbarrier_arrive(stats_empty_addr + ((int)((unsigned int)(correction_tile_cursor + tile_2 + correction_epoch_shift) % 2)) * 8);
                }
                correction_tile_cursor += num_kv_tiles_2;
                int _stage_stats_2 = (int)((unsigned int)(correction_tile_cursor + correction_epoch_shift) % 2);
                int _parity_stats_2 = (int)((unsigned int)(correction_tile_cursor + correction_epoch_shift) / 2 % 2);
                mbarrier_wait(stats_addr + (_stage_stats_2) * 8, _parity_stats_2);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float tmem_load_1[2];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x2.b32"
                    " {%0, %1}, [%2];"
                    : "=f"(tmem_load_1[0]), "=f"(tmem_load_1[1])
                    : "r"(taddr + 384 + (unsigned int)((correction_tile_cursor & 1) * 8) + (unsigned int)(n_half_1 * 4) + (unsigned int)corr_row));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                mbarrier_arrive(stats_empty_addr + ((int)((unsigned int)(correction_tile_cursor + correction_epoch_shift) % 2)) * 8);
                int _stage_stats_3 = (int)((unsigned int)(correction_tile_cursor + 1 + correction_epoch_shift) % 2);
                int _parity_stats_3 = (int)((unsigned int)(correction_tile_cursor + 1 + correction_epoch_shift) / 2 % 2);
                mbarrier_wait(stats_addr + (_stage_stats_3) * 8, _parity_stats_3);
                mbarrier_arrive(stats_empty_addr + ((int)((unsigned int)(correction_tile_cursor + 1 + correction_epoch_shift) % 2)) * 8);
                final_sum_val = tmem_load_1[0];
                final_max_val = tmem_load_1[1];
                const int epilogue_exchange_idx = n_half_1 * 64 + my_row_1;
                smem_epilogue_exchange[epilogue_exchange_idx] = final_sum_val;
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                final_sum_val = final_sum_val + smem_epilogue_exchange[epilogue_exchange_idx ^ 64];
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                mbarrier_wait(o_full_addr, _phase_o_full_0);
                _phase_o_full_0 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;");
                float inv_sum = approx_rcp(final_sum_val);
                int head_idx = cta_rank * 64 + my_row_1;
                float _log2_6;
                asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_6) : "f"(final_sum_val));
                float lse_log2 = __fmaf_rn(final_max_val, softmax_scale_log2, _log2_6);
                int o_offset = (batch_idx_2 * 128 + head_idx) * 512;
                float output_scale = 1.0f;
                if (seqlen_kv_b_2 > 0) {
                    #pragma unroll
                    for (int acc_stage_3 = 0; acc_stage_3 < 2; acc_stage_3++) {
                        #pragma unroll
                        for (int vs_local_1 = 0; vs_local_1 < 2; vs_local_1 += 2) {
                            int logical_vs = acc_stage_3 * 2 * 2 + n_half_1 * 2 + vs_local_1;
                            int o_base_epi = taddr + 128 + (unsigned int)(acc_stage_3 * 128) + (unsigned int)(vs_local_1 * 64) + (unsigned int)corr_row;
                            #pragma unroll 1
                            for (int c = 0; c < 128; c += 64) {
                                alignas(8) float _tmem_load_6[32];
                                tmem_ld_x8(&_tmem_load_6[0], o_base_epi + c);
                                tmem_ld_x8(&_tmem_load_6[8], o_base_epi + c + 8);
                                tmem_ld_x8(&_tmem_load_6[16], o_base_epi + c + 16);
                                tmem_ld_x8(&_tmem_load_6[24], o_base_epi + c + 24);
                                alignas(8) float _tmem_load_7[32];
                                tmem_ld_x8(&_tmem_load_7[0], o_base_epi + c + 32);
                                tmem_ld_x8(&_tmem_load_7[8], o_base_epi + c + 32 + 8);
                                tmem_ld_x8(&_tmem_load_7[16], o_base_epi + c + 32 + 16);
                                tmem_ld_x8(&_tmem_load_7[24], o_base_epi + c + 32 + 24);
                                alignas(8) unsigned int epilogue_packed_first[16];
                                alignas(8) unsigned int epilogue_packed_next[16];
                                const float2 _scale2_7 = {inv_sum * output_scale, inv_sum * output_scale};
                                #pragma unroll
                                for (int _ls = 0; _ls < 16; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_6)[_ls], _scale2_7);
                                #pragma unroll
                                for (int _lp = 0; _lp < 16; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_6[_lp*2 + 0], _tmem_load_6[_lp*2+1 + 0]));
                                    epilogue_packed_first[_lp] = *(uint32_t*)&_bf2;
                                }
                                const float2 _scale2_8 = {inv_sum * output_scale, inv_sum * output_scale};
                                #pragma unroll
                                for (int _ls = 0; _ls < 16; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_7)[_ls], _scale2_8);
                                #pragma unroll
                                for (int _lp = 0; _lp < 16; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_7[_lp*2 + 0], _tmem_load_7[_lp*2+1 + 0]));
                                    epilogue_packed_next[_lp] = *(uint32_t*)&_bf2;
                                }
                                int gmem_base = o_offset + logical_vs * 64 + c;
                                if (((unsigned long long)O & 31ull) == 0ull) {
                                    #pragma unroll
                                    for (int j = 0; j < 32; j += 16) {
                                        {
                                            const unsigned* _raw_stv8_9 = reinterpret_cast<const unsigned*>(epilogue_packed_first + (j / 2));
                                            asm volatile(
                                                "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                                :: "l"((void*)(O + (gmem_base + j))), "r"(_raw_stv8_9[0]), "r"(_raw_stv8_9[1]), "r"(_raw_stv8_9[2]), "r"(_raw_stv8_9[3]), "r"(_raw_stv8_9[4]), "r"(_raw_stv8_9[5]), "r"(_raw_stv8_9[6]), "r"(_raw_stv8_9[7]) : "memory");
                                        }
                                    }
                                    #pragma unroll
                                    for (int j_1 = 0; j_1 < 32; j_1 += 16) {
                                        {
                                            const unsigned* _raw_stv8_10 = reinterpret_cast<const unsigned*>(epilogue_packed_next + (j_1 / 2));
                                            asm volatile(
                                                "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                                :: "l"((void*)(O + (gmem_base + 32 + j_1))), "r"(_raw_stv8_10[0]), "r"(_raw_stv8_10[1]), "r"(_raw_stv8_10[2]), "r"(_raw_stv8_10[3]), "r"(_raw_stv8_10[4]), "r"(_raw_stv8_10[5]), "r"(_raw_stv8_10[6]), "r"(_raw_stv8_10[7]) : "memory");
                                        }
                                    }
                                } else {
                                    #pragma unroll
                                    for (int j_2 = 0; j_2 < 32; j_2 += 8) {
                                        reinterpret_cast<int4*>(O + (gmem_base + j_2))[0] = reinterpret_cast<int4*>(epilogue_packed_first + (j_2 / 2))[0];
                                    }
                                    #pragma unroll
                                    for (int j_3 = 0; j_3 < 32; j_3 += 8) {
                                        reinterpret_cast<int4*>(O + (gmem_base + 32 + j_3))[0] = reinterpret_cast<int4*>(epilogue_packed_next + (j_3 / 2))[0];
                                    }
                                }
                            }
                        }
                    }
                }
                if (seqlen_kv_b_2 <= 0) {
                    #pragma unroll
                    for (int acc_stage_4 = 0; acc_stage_4 < 2; acc_stage_4++) {
                        alignas(8) unsigned int zero_words[4];
                        #pragma unroll
                        for (int w = 0; w < 4; w++) {
                            zero_words[w] = 0;
                        }
                        #pragma unroll
                        for (int vs = 0; vs < 2; vs++) {
                            #pragma unroll
                            for (int c_1 = 0; c_1 < 64; c_1 += 8) {
                                reinterpret_cast<int4*>(O + (o_offset + (acc_stage_4 * 4 + n_half_1 * 2 + vs) * 64 + c_1))[0] = reinterpret_cast<int4*>(zero_words)[0];
                            }
                        }
                    }
                }
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(o_empty_addr), "r"(0) : "memory");
                correction_epoch_shift += 2;
                mbarrier_wait(work_full_addr + (correction_work_stage) * 8, _phase_work_full_3);
                uint32_t clc_valid_2 = 0;
                uint32_t clc_ctaid_x_2;
                uint32_t clc_ctaid_y_2;
                uint32_t clc_ctaid_z_2;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                    "}\n"
                    : "=r"(clc_ctaid_x_2), "=r"(clc_ctaid_y_2), "=r"(clc_ctaid_z_2), "=r"(clc_valid_2)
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
                if (correction_work_stage == 2) { correction_work_stage = 0; _phase_work_full_3 ^= 1; }
                unsigned int correction_work_valid = clc_valid_2;
                if (correction_work_valid == 0) {
                    break;
                }
                correction_work_idx = clc_ctaid_z_2 * (unsigned int)value_split_count + clc_ctaid_x_2 / 2;
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
    // ---- Role: empty0 ----
    } else if (warp == 8) {
        { // empty0_main
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_q))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_k))) : "memory");
            asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_v))) : "memory");
            const int wg2_dummy_2 = 0;
            unsigned int mma_kv_stage = 0;
            unsigned int mma_kv_token = 0;
            int mma_tile_cursor = 0;
            unsigned int mma_work_idx = blockIdx.z * value_split_count + blockIdx.x / 2;
            unsigned int mma_work_stage = 0;
            unsigned int _phase_tmem_scrubbed_0 = 0;
            mbarrier_wait(tmem_scrubbed_addr, _phase_tmem_scrubbed_0);
            _phase_tmem_scrubbed_0 ^= 1;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            unsigned int _phase_q_full_0 = 0;
            unsigned int _phase_kv_full = 0;
            unsigned int _phase_o_empty_0 = 1;
            unsigned int _phase_work_full_4 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_3 = 0; work_idx_3 < total_work_items; work_idx_3++) {
                unsigned int mma_ordered_work_idx = mma_work_idx;
                int mma_ordered_len = -1;
                if ((unsigned long long)work_order != 0ull) {
                    if (total_work_items > 74) {
                        if (total_work_items <= 1024) {
                            mma_ordered_work_idx = (unsigned int)work_order[(int)mma_work_idx];
                            mma_ordered_len = work_order[1024 + (int)mma_work_idx];
                        }
                    }
                }
                if (cta_rank != 0) {
                    break;
                }
                int batch_idx_3 = mma_ordered_work_idx;
                int drp_request_3 = 0;
                int seqlen_kv_b_3 = mma_ordered_len;
                drp_request_3 = (int)((unsigned int)batch_idx_3 / (unsigned int)value_split_count);
                if (seqlen_kv_b_3 < 0) {
                    seqlen_kv_b_3 = seq_lens_kv[drp_request_3] - value_split_count + (int)((unsigned int)batch_idx_3 % (unsigned int)value_split_count) + 1;
                }
                int _max_0_4 = ((seqlen_kv_b_3) > (0) ? (seqlen_kv_b_3) : (0));
                seqlen_kv_b_3 = _max_0_4;
                int _min_1_3 = ((seqlen_kv_b_3) < (max_pages_per_seq * 32) ? (seqlen_kv_b_3) : (max_pages_per_seq * 32));
                seqlen_kv_b_3 = _min_1_3;
                int total_kv_tiles_3 = (seqlen_kv_b_3 + 128 - 1) / 128;
                int start_tile_3 = 0;
                int num_kv_tiles_3 = ((total_kv_tiles_3) > (1) ? (total_kv_tiles_3) : (1));
                if (cta_rank == 0) {
                    mbarrier_wait(q_full_addr, _phase_q_full_0);
                    _phase_q_full_0 ^= 1;
                    int first_pv = 1;
                    #pragma unroll 1
                    for (int tile_3 = 0; tile_3 < num_kv_tiles_3; tile_3++) {
                        int phase_2 = (mma_tile_cursor + tile_3) % 2;
                        int _stage_s_empty = (int)((unsigned int)(mma_tile_cursor + tile_3) % 2);
                        int _parity_s_empty = (int)((unsigned int)(mma_tile_cursor + tile_3) / 2 % 2) ^ 1;
                        mbarrier_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                        int score_col = ((phase_2 != 0) ? 64 : 0);
                        #pragma unroll
                        for (int n_2 = 0; n_2 < 8; n_2++) {
                            uint32_t _mbar_token_6 = mbarrier_try_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                            mma_kv_token = _mbar_token_6;
                            mbarrier_wait_token(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full, mma_kv_token);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _mma_a_lo_0 = (((smem_q_addr) >> 4) & 0x3FFF) + (n_2) * 512;
                            int _mma_b_lo_0 = (((smem_kv_addr) >> 4) & 0x3FFF) + (mma_kv_stage) * 512;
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
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"((tmem_tmem_scratch + (score_col))), "r"(((n_2 == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                            mma_kv_stage += 1;
                            if (mma_kv_stage == 15) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                        }
                        uint32_t _mbar_token_7 = mbarrier_try_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                        mma_kv_token = _mbar_token_7;
                        mbarrier_wait_token(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full, mma_kv_token);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int _mma_a_lo_1 = (((smem_q_addr) >> 4) & 0x3FFF) + (8) * 512;
                        int _mma_b_lo_1 = (((smem_kv_addr) >> 4) & 0x3FFF) + (mma_kv_stage) * 512;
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
                    "mov.b32 id, 136316048;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 2;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_1), "r"(_mma_b_lo_1), "r"((tmem_tmem_scratch + (score_col))), "r"(1) : "memory");
                        elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                        elect_commit_cg2_multicast(s_full_addr + ((int)((unsigned int)(mma_tile_cursor + tile_3) % 2)) * 8, (uint16_t)(3));
                        mma_kv_stage += 1;
                        if (mma_kv_stage == 15) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                        if (tile_3 > 0) {
                            int prev_phase = (mma_tile_cursor + tile_3 - 1) % 2;
                            mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                            _phase_o_empty_0 ^= 1;
                            int _stage_p_full = (int)((unsigned int)(mma_tile_cursor + tile_3 - 1) % 2);
                            int _parity_p_full = (int)((unsigned int)(mma_tile_cursor + tile_3 - 1) / 2 % 2);
                            mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                            #pragma unroll
                            for (int ps_3 = 0; ps_3 < 4; ps_3++) {
                                int p_stage_1 = prev_phase * 4 + ps_3;
                                #pragma unroll
                                for (int acc_stage_5 = 0; acc_stage_5 < 2; acc_stage_5++) {
                                    uint32_t _mbar_token_8 = mbarrier_try_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                                    mma_kv_token = _mbar_token_8;
                                    int output_col = 128 + acc_stage_5 * 128;
                                    mbarrier_wait_token(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full, mma_kv_token);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    int _mma_a_lo_2 = (((smem_p_addr) >> 4) & 0x3FFF) + (p_stage_1) * 256;
                                    int _mma_b_lo_2 = ((((smem_vhalf_addr) >> 4) & 0x3FFF) | 0x1000000) + (mma_kv_stage) * 512;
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
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 138478736;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_2), "r"(_mma_b_lo_2), "r"((tmem_tmem_scratch + (output_col))), "r"(((((ps_3 == 0) ? first_pv : 0)) ? 0 : 1)) : "memory");
                                    elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                                    mma_kv_stage += 1;
                                    if (mma_kv_stage == 15) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                                }
                            }
                            first_pv = 0;
                            elect_commit_cg2_multicast(p_empty_addr + ((int)((unsigned int)(mma_tile_cursor + tile_3 - 1) % 2)) * 8, (uint16_t)(3));
                            elect_commit_cg2_multicast(o_full_addr, (uint16_t)(3));
                        }
                    }
                    mma_tile_cursor += num_kv_tiles_3;
                    int last_phase = (mma_tile_cursor - 1) % 2;
                    mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                    _phase_o_empty_0 ^= 1;
                    int _stage_p_full_1 = (int)((unsigned int)(mma_tile_cursor - 1) % 2);
                    int _parity_p_full_1 = (int)((unsigned int)(mma_tile_cursor - 1) / 2 % 2);
                    mbarrier_wait(p_full_addr + (_stage_p_full_1) * 8, _parity_p_full_1);
                    #pragma unroll
                    for (int ps_4 = 0; ps_4 < 4; ps_4++) {
                        int p_stage_last = last_phase * 4 + ps_4;
                        #pragma unroll
                        for (int acc_stage_6 = 0; acc_stage_6 < 2; acc_stage_6++) {
                            uint32_t _mbar_token_9 = mbarrier_try_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                            mma_kv_token = _mbar_token_9;
                            int output_col_d = 128 + acc_stage_6 * 128;
                            mbarrier_wait_token(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full, mma_kv_token);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _mma_a_lo_3 = (((smem_p_addr) >> 4) & 0x3FFF) + (p_stage_last) * 256;
                            int _mma_b_lo_3 = ((((smem_vhalf_addr) >> 4) & 0x3FFF) | 0x1000000) + (mma_kv_stage) * 512;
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
                    "mov.b32 bdhi, 0x40004040;\n\t"
                    "mov.b32 id, 138478736;\n\t"
                    "mov.b32 alo, %0;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p0;\n\t"
                    "add.u32 alo, alo, 2;\n\t"
                    "add.u32 blo, blo, 128;\n\t"
                    "mov.b64 da, {alo, adhi};\n\t"
                    "mov.b64 db, {blo, bdhi};\n\t"
                    "@leader tcgen05.mma.cta_group::2.kind::f16 [%2], da, db, id, {m0, m1, m2, m3, m4, m5, m6, m7}, p1;\n\t"
                    "}\n"
                    :: "r"(_mma_a_lo_3), "r"(_mma_b_lo_3), "r"((tmem_tmem_scratch + (output_col_d))), "r"(((((ps_4 == 0) ? first_pv : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                            mma_kv_stage += 1;
                            if (mma_kv_stage == 15) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                        }
                    }
                    elect_commit_cg2_multicast(p_empty_addr + ((int)((unsigned int)(mma_tile_cursor - 1) % 2)) * 8, (uint16_t)(3));
                    elect_commit_cg2_multicast(o_full_addr, (uint16_t)(3));
                    elect_commit_cg2_multicast(q_empty_addr, (uint16_t)(3));
                    mbarrier_wait(work_full_addr + (mma_work_stage) * 8, _phase_work_full_4);
                    uint32_t clc_valid_3 = 0;
                    uint32_t clc_ctaid_x_3;
                    uint32_t clc_ctaid_y_3;
                    uint32_t clc_ctaid_z_3;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%4];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %3, 1, 0, p1;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                        "}\n"
                        : "=r"(clc_ctaid_x_3), "=r"(clc_ctaid_y_3), "=r"(clc_ctaid_z_3), "=r"(clc_valid_3)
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
                    if (mma_work_stage == 2) { mma_work_stage = 0; _phase_work_full_4 ^= 1; }
                    unsigned int mma_work_valid = clc_valid_3;
                    if (mma_work_valid == 0) {
                        break;
                    }
                    mma_work_idx = clc_ctaid_z_3 * (unsigned int)value_split_count + clc_ctaid_x_3 / 2;
                }
            }
            if (cta_rank == 0) {
                int _stage_s_empty_1 = (int)((unsigned int)mma_tile_cursor % 2);
                int _parity_s_empty_1 = (int)((unsigned int)mma_tile_cursor / 2 % 2) ^ 1;
                mbarrier_wait(s_empty_addr + (_stage_s_empty_1) * 8, _parity_s_empty_1);
                int _stage_s_empty_2 = (int)((unsigned int)(mma_tile_cursor + 1) % 2);
                int _parity_s_empty_2 = (int)((unsigned int)(mma_tile_cursor + 1) / 2 % 2) ^ 1;
                mbarrier_wait(s_empty_addr + (_stage_s_empty_2) * 8, _parity_s_empty_2);
                mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                _phase_o_empty_0 ^= 1;
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            int tmem_dealloc_peer_rank = cta_rank ^ 1;
            asm volatile(
                "{\n\t"
                ".reg .b32 remAddr32;\n\t"
                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                "}"
                :: "r"(tmem_dealloc_peer_addr), "r"(tmem_dealloc_peer_rank) : "memory");
            mbarrier_wait(tmem_dealloc_peer_addr, 0);
            asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
        }
    // ---- Role: empty1 ----
    } else if (warp == 10) {
        { // empty1_main
            const int wg2_dummy_3 = 0;
            unsigned int _phase_throttle_full = 0;
            unsigned int _phase_work_empty = 1;
            unsigned int _phase_work_full_5 = 0;
            if (cta_rank == 0) {
                unsigned int scheduler_work_idx = blockIdx.z * value_split_count + blockIdx.x / 2;
                unsigned int scheduler_prod_stage = 0;
                unsigned int scheduler_cons_stage = 0;
                unsigned int scheduler_throttle_stage = 0;
                #pragma unroll 1
                for (unsigned int _work_iter_1 = 0; _work_iter_1 < total_work_items; _work_iter_1++) {
                    mbarrier_wait(throttle_full_addr + (scheduler_throttle_stage) * 8, _phase_throttle_full);
                    mbarrier_arrive(throttle_empty_addr + (scheduler_throttle_stage) * 8);
                    scheduler_throttle_stage += 1;
                    if (scheduler_throttle_stage == 2) { scheduler_throttle_stage = 0; _phase_throttle_full ^= 1; }
                    mbarrier_wait(work_empty_addr + (scheduler_prod_stage) * 8, _phase_work_empty);
                    if (lane < 2) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(work_full_addr + (scheduler_prod_stage) * 8), "r"(lane), "r"((uint32_t)(16)) : "memory");
                    }
                    if (elect_sync()) {
                        asm volatile(
                            "fence.proxy.async.shared::cta;\n\t"
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.multicast::cluster::all.b128"
                                " [%0], [%1];"
                            :: "r"(work_response_addr + scheduler_prod_stage * 16 + 0 * 16), "r"(work_full_addr + scheduler_prod_stage * 8)
                            : "memory");
                    }
                    scheduler_prod_stage += 1;
                    if (scheduler_prod_stage == 2) { scheduler_prod_stage = 0; _phase_work_empty ^= 1; }
                    mbarrier_wait(work_full_addr + (scheduler_cons_stage) * 8, _phase_work_full_5);
                    uint32_t clc_valid_4 = 0;
                    uint32_t clc_ctaid_x_4;
                    uint32_t clc_ctaid_y_4;
                    uint32_t clc_ctaid_z_4;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%4];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %3, 1, 0, p1;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 {%0, %1, %2, _}, clc_r;\n\t"
                        "}\n"
                        : "=r"(clc_ctaid_x_4), "=r"(clc_ctaid_y_4), "=r"(clc_ctaid_z_4), "=r"(clc_valid_4)
                        : "r"(work_response_addr + scheduler_cons_stage * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(work_empty_addr + (scheduler_cons_stage) * 8), "r"(0) : "memory");
                    scheduler_cons_stage += 1;
                    if (scheduler_cons_stage == 2) { scheduler_cons_stage = 0; _phase_work_full_5 ^= 1; }
                    unsigned int scheduler_work_valid = clc_valid_4;
                    if (scheduler_work_valid == 0) {
                        break;
                    }
                    scheduler_work_idx = clc_ctaid_z_4 * (unsigned int)value_split_count + clc_ctaid_x_4 / 2;
                }
                #pragma unroll
                for (int _tail = 0; _tail < 2; _tail++) {
                    mbarrier_wait(work_empty_addr + (scheduler_prod_stage) * 8, _phase_work_empty);
                    scheduler_prod_stage += 1;
                    if (scheduler_prod_stage == 2) { scheduler_prod_stage = 0; _phase_work_empty ^= 1; }
                }
            }
        }
    }

    // Cleanup
}

} // extern "C"
