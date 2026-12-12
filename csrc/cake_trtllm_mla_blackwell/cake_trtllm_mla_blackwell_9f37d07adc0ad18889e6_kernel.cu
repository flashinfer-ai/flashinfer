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

#define USE_PDL 1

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

__device__ __forceinline__ float2 mul_f32x2_rn_noftz(float2 a, float2 b) {
    float2 r;
    asm("mul.rn.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(const unsigned long long*)&a),
          "l"(*(const unsigned long long*)&b));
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



__device__ __forceinline__ void tmem_ld_x4(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32"
        " {%0, %1, %2, %3}, [%4];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
        : "r"(tmem_addr));
}


extern "C" {

__global__ __launch_bounds__(384) __cluster_dims__(2,1,1) void
kernel_cake_trtllm_mla_blackwell_9f37d07adc0ad18889e6(const __grid_constant__ CUtensorMap tmap_q, const __grid_constant__ CUtensorMap tmap_k_nope, const __grid_constant__ CUtensorMap tmap_k_rope, const __grid_constant__ CUtensorMap tmap_v, __nv_bfloat16* __restrict__ O, int* __restrict__ seq_lens_kv, int* __restrict__ page_table, float* __restrict__ sinks, float softmax_scale_log2, float bmm2_scale, int num_split, int total_work_items, int max_pages_per_seq, int enable_sink, int q_len, int page_shift)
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
    #define kv_full_addr (mbar_base + 16)
    #define kv_empty_addr (mbar_base + 152)
    #define s_full_addr (mbar_base + 288)
    #define s_empty_addr (mbar_base + 304)
    #define p_full_addr (mbar_base + 320)
    #define p_empty_addr (mbar_base + 328)
    #define o_empty_addr (mbar_base + 336)
    #define stats_addr (mbar_base + 344)
    #define stats_empty_addr (mbar_base + 360)
    #define o_full_addr (mbar_base + 376)
    #define tmem_dealloc_peer_addr (mbar_base + 384)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 2;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 2;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Prologue
    __nv_bfloat16* smem_q = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_q_addr = smem + 1024;
    __nv_bfloat16* smem_kv = reinterpret_cast<__nv_bfloat16*>(smem_raw + 74752);
    const int smem_kv_addr = smem + 74752;
    __nv_bfloat16* smem_v = reinterpret_cast<__nv_bfloat16*>(smem_raw + 74752);
    const int smem_v_addr = smem + 74752;
    __nv_bfloat16* smem_p = reinterpret_cast<__nv_bfloat16*>(smem_raw + 214016);
    const int smem_p_addr = smem + 214016;
    float* smem_softmax_exchange = reinterpret_cast<float*>(smem_raw + 230400);
    const int smem_softmax_exchange_addr = smem + 230400;
    float* smem_epilogue_exchange = reinterpret_cast<float*>(smem_raw + 230912);
    const int smem_epilogue_exchange_addr = smem + 230912;
    __nv_bfloat16* smem_ostage = reinterpret_cast<__nv_bfloat16*>(smem_raw + 1024);
    const int smem_ostage_addr = smem + 1024;

    // Kernel setup ops
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_q))) : "memory"); }
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_k_nope))) : "memory"); }
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_k_rope))) : "memory"); }
    if (warp == 8) { asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)((&tmap_v))) : "memory"); }
    if (warp == 10) {
        if (cluster_id < (unsigned int)total_work_items) {
            if (elect_sync()) {
                int hb_i = 0;
                int hs_i = 0;
                unsigned int pair_idx = (unsigned int)(int)cluster_id / (unsigned int)q_len;
                unsigned int q_tok = (unsigned int)(int)cluster_id % (unsigned int)q_len;
                unsigned int req = pair_idx / (unsigned int)num_split;
                hs_i = (int)(pair_idx % (unsigned int)num_split);
                hb_i = (int)(req * (unsigned int)q_len + q_tok);
                unsigned int hint_batch = (unsigned int)hb_i;
                unsigned int hint_request = hint_batch / (unsigned int)q_len;
                asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(seq_lens_kv + hint_request)));
                if (max_pages_per_seq > 0) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"((uint64_t)(page_table + hint_request * (unsigned int)max_pages_per_seq)));
                }
                int hint_q_row = (int)hint_batch * 128 + cta_rank * 64;
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(0)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(1)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(2)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(3)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(4)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(5)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(6)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(7)) : "memory");
                asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];" :: "l"((uint64_t)((&tmap_q))), "r"((int)(0)), "r"((int)(hint_q_row)), "r"((int)(8)) : "memory");
            }
        }
    }

    // Mbarrier init (49 barriers at smem_raw[0..392))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // q_empty: 1 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            // --- pipeline 'kv_pipe' ---
            // kv_full: 17 barriers, init_count=1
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
            mbarrier_init(smem + 136, 1);
            mbarrier_init(smem + 144, 1);
            // kv_empty: 17 barriers, init_count=1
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
            mbarrier_init(smem + 272, 1);
            mbarrier_init(smem + 280, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 288, 1);
            mbarrier_init(smem + 296, 1);
            // s_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 304, 256);
            mbarrier_init(smem + 312, 256);
            // p_full: 1 barriers, init_count=256
            mbarrier_init(smem + 320, 256);
            // p_empty: 1 barriers, init_count=1
            mbarrier_init(smem + 328, 1);
            // o_empty: 1 barriers, init_count=256
            mbarrier_init(smem + 336, 256);
            // stats: 2 barriers, init_count=128
            mbarrier_init(smem + 344, 128);
            mbarrier_init(smem + 352, 128);
            // stats_empty: 2 barriers, init_count=128
            mbarrier_init(smem + 360, 128);
            mbarrier_init(smem + 368, 128);
            // o_full: 1 barriers, init_count=1
            mbarrier_init(smem + 376, 1);
            // tmem_dealloc_peer: 1 barriers, init_count=32
            mbarrier_init(smem + 384, 32);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 392);
    if (warp == 0) {
        int _tmem_hold = smem + 392;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_tmem_scratch = taddr;

    // ---- Role: softmax_wg ----
    if (warp <= 3) {
        { // softmax_wg_main
            const int wg_dummy_inc = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            const int tmem_row_base = warp % 2 * 32;
            const int n_half = warp % 4 / 2;
            const int my_row = tmem_row_base + lane;
            const int exchange_idx = n_half * 64 + my_row;
            const int s_lane_base = warp % 4 * 32;
            int softmax_tile_cursor = 0;
            #pragma unroll 1
            for (unsigned int work_idx = cluster_id; work_idx < total_work_items; work_idx += num_clusters) {
                int batch_idx = 0;
                int split_idx = 0;
                unsigned int pair_idx_1 = (unsigned int)work_idx / (unsigned int)q_len;
                unsigned int q_tok_1 = (unsigned int)work_idx % (unsigned int)q_len;
                unsigned int req_1 = pair_idx_1 / (unsigned int)num_split;
                split_idx = (int)(pair_idx_1 % (unsigned int)num_split);
                batch_idx = (int)(req_1 * (unsigned int)q_len + q_tok_1);
                int drp_request = 0;
                int seqlen_kv_b = 0;
                drp_request = (int)((unsigned int)batch_idx / (unsigned int)q_len);
                seqlen_kv_b = seq_lens_kv[drp_request] - q_len + (int)((unsigned int)batch_idx % (unsigned int)q_len) + 1;
                int _min_1 = ((seqlen_kv_b) < (max_pages_per_seq << 5 + page_shift) ? (seqlen_kv_b) : (max_pages_per_seq << 5 + page_shift));
                int _max_0 = ((_min_1) > (0) ? (_min_1) : (0));
                seqlen_kv_b = _max_0;
                int total_kv_tiles = (seqlen_kv_b + 128 - 1) / 128;
                int tiles_per_split = (total_kv_tiles + num_split - 1) / num_split;
                int start_tile = split_idx * tiles_per_split;
                int end_tile_raw = start_tile + tiles_per_split;
                int end_tile = ((end_tile_raw < total_kv_tiles) ? end_tile_raw : total_kv_tiles);
                int num_kv_tiles = end_tile - start_tile;
                if (num_kv_tiles <= 0) {
                    continue;
                }
                float row_max_val = -CUDART_INF_F;
                float row_sum_val = 0.0f;
                #pragma unroll 1
                for (int tile = 0; tile < num_kv_tiles; tile++) {
                    int pipeline_tile = softmax_tile_cursor + tile;
                    int phase = pipeline_tile % 2;
                    int _stage_s_full = (int)((unsigned int)(softmax_tile_cursor + tile) % 2);
                    int _parity_s_full = (int)((unsigned int)(softmax_tile_cursor + tile) / 2 % 2);
                    mbarrier_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int s_off = ((phase != 0) ? 64 : 0);
                    int s_base = taddr + (unsigned int)s_off + (unsigned int)(s_lane_base << 16);
                    alignas(8) float _tmem_load_0[64];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(_tmem_load_0[0]), "=f"(_tmem_load_0[1]), "=f"(_tmem_load_0[2]), "=f"(_tmem_load_0[3]), "=f"(_tmem_load_0[4]), "=f"(_tmem_load_0[5]), "=f"(_tmem_load_0[6]), "=f"(_tmem_load_0[7]), "=f"(_tmem_load_0[8]), "=f"(_tmem_load_0[9]), "=f"(_tmem_load_0[10]), "=f"(_tmem_load_0[11]), "=f"(_tmem_load_0[12]), "=f"(_tmem_load_0[13]), "=f"(_tmem_load_0[14]), "=f"(_tmem_load_0[15]), "=f"(_tmem_load_0[16]), "=f"(_tmem_load_0[17]), "=f"(_tmem_load_0[18]), "=f"(_tmem_load_0[19]), "=f"(_tmem_load_0[20]), "=f"(_tmem_load_0[21]), "=f"(_tmem_load_0[22]), "=f"(_tmem_load_0[23]), "=f"(_tmem_load_0[24]), "=f"(_tmem_load_0[25]), "=f"(_tmem_load_0[26]), "=f"(_tmem_load_0[27]), "=f"(_tmem_load_0[28]), "=f"(_tmem_load_0[29]), "=f"(_tmem_load_0[30]), "=f"(_tmem_load_0[31])
                        : "r"(s_base));
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                        " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                        : "=f"(_tmem_load_0[32]), "=f"(_tmem_load_0[33]), "=f"(_tmem_load_0[34]), "=f"(_tmem_load_0[35]), "=f"(_tmem_load_0[36]), "=f"(_tmem_load_0[37]), "=f"(_tmem_load_0[38]), "=f"(_tmem_load_0[39]), "=f"(_tmem_load_0[40]), "=f"(_tmem_load_0[41]), "=f"(_tmem_load_0[42]), "=f"(_tmem_load_0[43]), "=f"(_tmem_load_0[44]), "=f"(_tmem_load_0[45]), "=f"(_tmem_load_0[46]), "=f"(_tmem_load_0[47]), "=f"(_tmem_load_0[48]), "=f"(_tmem_load_0[49]), "=f"(_tmem_load_0[50]), "=f"(_tmem_load_0[51]), "=f"(_tmem_load_0[52]), "=f"(_tmem_load_0[53]), "=f"(_tmem_load_0[54]), "=f"(_tmem_load_0[55]), "=f"(_tmem_load_0[56]), "=f"(_tmem_load_0[57]), "=f"(_tmem_load_0[58]), "=f"(_tmem_load_0[59]), "=f"(_tmem_load_0[60]), "=f"(_tmem_load_0[61]), "=f"(_tmem_load_0[62]), "=f"(_tmem_load_0[63])
                        : "r"(s_base + 32));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    int abs_tile = start_tile + tile;
                    int tail_valid = seqlen_kv_b - abs_tile * 128 - n_half * 64;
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
                    if (!(_thresh_mask_2 & (1u << 0))) _tmem_load_0[0] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 1))) _tmem_load_0[1] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 2))) _tmem_load_0[2] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 3))) _tmem_load_0[3] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 4))) _tmem_load_0[4] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 5))) _tmem_load_0[5] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 6))) _tmem_load_0[6] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 7))) _tmem_load_0[7] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 8))) _tmem_load_0[8] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 9))) _tmem_load_0[9] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 10))) _tmem_load_0[10] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 11))) _tmem_load_0[11] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 12))) _tmem_load_0[12] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 13))) _tmem_load_0[13] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 14))) _tmem_load_0[14] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 15))) _tmem_load_0[15] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 16))) _tmem_load_0[16] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 17))) _tmem_load_0[17] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 18))) _tmem_load_0[18] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 19))) _tmem_load_0[19] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 20))) _tmem_load_0[20] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 21))) _tmem_load_0[21] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 22))) _tmem_load_0[22] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 23))) _tmem_load_0[23] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 24))) _tmem_load_0[24] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 25))) _tmem_load_0[25] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 26))) _tmem_load_0[26] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 27))) _tmem_load_0[27] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 28))) _tmem_load_0[28] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 29))) _tmem_load_0[29] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 30))) _tmem_load_0[30] = -CUDART_INF_F;
                    if (!(_thresh_mask_2 & (1u << 31))) _tmem_load_0[31] = -CUDART_INF_F;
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
                    if (!(_thresh_mask_4 & (1u << 0))) _tmem_load_0[32] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 1))) _tmem_load_0[33] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 2))) _tmem_load_0[34] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 3))) _tmem_load_0[35] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 4))) _tmem_load_0[36] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 5))) _tmem_load_0[37] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 6))) _tmem_load_0[38] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 7))) _tmem_load_0[39] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 8))) _tmem_load_0[40] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 9))) _tmem_load_0[41] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 10))) _tmem_load_0[42] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 11))) _tmem_load_0[43] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 12))) _tmem_load_0[44] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 13))) _tmem_load_0[45] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 14))) _tmem_load_0[46] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 15))) _tmem_load_0[47] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 16))) _tmem_load_0[48] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 17))) _tmem_load_0[49] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 18))) _tmem_load_0[50] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 19))) _tmem_load_0[51] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 20))) _tmem_load_0[52] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 21))) _tmem_load_0[53] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 22))) _tmem_load_0[54] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 23))) _tmem_load_0[55] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 24))) _tmem_load_0[56] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 25))) _tmem_load_0[57] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 26))) _tmem_load_0[58] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 27))) _tmem_load_0[59] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 28))) _tmem_load_0[60] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 29))) _tmem_load_0[61] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 30))) _tmem_load_0[62] = -CUDART_INF_F;
                    if (!(_thresh_mask_4 & (1u << 31))) _tmem_load_0[63] = -CUDART_INF_F;
                    float2 _reg_reduce_max2_7 = {-CUDART_INF_F, -CUDART_INF_F};
                    row_max_x32_accum(&_tmem_load_0[0], _reg_reduce_max2_7);
                    row_max_x32_accum(&_tmem_load_0[32], _reg_reduce_max2_7);
                    float _reg_array_reduce_6 = row_max_reduce(_reg_reduce_max2_7);
                    float _max_0_1;
                    asm("max.f32 %0, %1, %2;" : "=f"(_max_0_1) : "f"(_reg_array_reduce_6), "f"(row_max_val));
                    smem_softmax_exchange[exchange_idx] = _max_0_1;
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    float _max_1;
                    asm("max.f32 %0, %1, %2;" : "=f"(_max_1) : "f"(_max_0_1), "f"(smem_softmax_exchange[exchange_idx ^ 64]));
                    asm volatile("barrier.sync 2, 128;" ::: "memory");
                    float no_correction = (((_max_1 - row_max_val) * softmax_scale_log2 <= 0.0f) ? 1.0f : 0.0f);
                    float delta = softmax_scale_log2 * (row_max_val - _max_1);
                    float exp_delta = approx_exp2(delta);
                    float acc_scale = ((row_max_val > -CUDART_INF_F) ? exp_delta : 1.0f);
                    row_max_val = _max_1;
                    float safe_max = ((_max_1 == -CUDART_INF_F) ? 0.0f : _max_1);
                    float max_scaled = safe_max * softmax_scale_log2;
                    #pragma unroll
                    for (int i = 0; i < 64; i++) {
                        float _exp2_8 = approx_exp2(__fmaf_rn(_tmem_load_0[i], softmax_scale_log2, -max_scaled));
                        _tmem_load_0[i] = _exp2_8;
                    }
                    float2 _reg_reduce_sum2_10 = make_float2(0.0f, 0.0f);
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[0], _tmem_load_0[1]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[2], _tmem_load_0[3]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[4], _tmem_load_0[5]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[6], _tmem_load_0[7]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[8], _tmem_load_0[9]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[10], _tmem_load_0[11]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[12], _tmem_load_0[13]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[14], _tmem_load_0[15]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[16], _tmem_load_0[17]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[18], _tmem_load_0[19]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[20], _tmem_load_0[21]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[22], _tmem_load_0[23]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[24], _tmem_load_0[25]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[26], _tmem_load_0[27]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[28], _tmem_load_0[29]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[30], _tmem_load_0[31]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[32], _tmem_load_0[33]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[34], _tmem_load_0[35]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[36], _tmem_load_0[37]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[38], _tmem_load_0[39]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[40], _tmem_load_0[41]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[42], _tmem_load_0[43]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[44], _tmem_load_0[45]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[46], _tmem_load_0[47]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[48], _tmem_load_0[49]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[50], _tmem_load_0[51]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[52], _tmem_load_0[53]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[54], _tmem_load_0[55]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[56], _tmem_load_0[57]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[58], _tmem_load_0[59]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[60], _tmem_load_0[61]));
                    _reg_reduce_sum2_10 = add_f32x2_rn_noftz(_reg_reduce_sum2_10, make_float2(_tmem_load_0[62], _tmem_load_0[63]));
                    float _reg_array_reduce_9 = _reg_reduce_sum2_10.x + _reg_reduce_sum2_10.y;
                    row_sum_val = __fmaf_rn(row_sum_val, acc_scale, _reg_array_reduce_9);
                    int _stage_stats_empty = (int)((unsigned int)(softmax_tile_cursor + tile) % 2);
                    int _parity_stats_empty = (int)((unsigned int)(softmax_tile_cursor + tile) / 2 % 2) ^ 1;
                    mbarrier_wait(stats_empty_addr + (_stage_stats_empty) * 8, _parity_stats_empty);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) float meta[4];
                    meta[0] = row_sum_val;
                    meta[1] = row_max_val;
                    meta[2] = acc_scale;
                    meta[3] = no_correction;
                    int meta_addr = taddr + 384 + (unsigned int)(phase * 8) + (unsigned int)(n_half * 4) + (unsigned int)(s_lane_base << 16);
                    tmem_st_x4_f32(meta_addr, meta);
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(stats_addr + ((int)((unsigned int)(softmax_tile_cursor + tile) % 2)) * 8);
                    int _parity_p_empty = (int)((unsigned int)(softmax_tile_cursor + tile) % 2) ^ 1;
                    mbarrier_wait(p_empty_addr, _parity_p_empty);
                    const int p_row = my_row;
                    alignas(8) unsigned int _tmem_load_0_bf16[32];
                    #pragma unroll
                    for (int _lp = 0; _lp < 32; _lp++) {
                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_0[_lp*2 + 0], _tmem_load_0[_lp*2+1 + 0]));
                        _tmem_load_0_bf16[_lp] = *(uint32_t*)&_bf2;
                    }
                    #pragma unroll
                    for (int ps_local = 0; ps_local < 2; ps_local++) {
                        int ps = n_half * 2 + ps_local;
                        int p_stage = ps;
                        int p_base_smem = smem_p_addr + (unsigned int)(p_stage * 4096);
                        #pragma unroll
                        for (int vec = 0; vec < 4; vec++) {
                            int pv_off = ps_local * 16 + vec * 4;
                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((p_base_smem + (p_row * 64 + vec * 16 ^ (p_row * 64 + vec * 16 >> 7 & 3) << 4))), "r"(_tmem_load_0_bf16[pv_off]), "r"(_tmem_load_0_bf16[pv_off + 1]), "r"(_tmem_load_0_bf16[pv_off + 2]), "r"(_tmem_load_0_bf16[pv_off + 3]) : "memory");
                        }
                    }
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(p_full_addr), "r"(0) : "memory");
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(s_empty_addr + ((int)((unsigned int)(softmax_tile_cursor + tile) % 2)) * 8), "r"(0) : "memory");
                }
                softmax_tile_cursor += num_kv_tiles;
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        }
    }
    // ---- Role: correction_wg ----
    if (warp >= 4 && warp <= 7) {
        { // correction_wg_main
            const int wg_dummy_inc_1 = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            const int tmem_row_base_1 = warp % 2 * 32;
            const int n_half_1 = warp % 4 / 2;
            const int my_row_1 = tmem_row_base_1 + lane;
            const int corr_row = warp % 4 * 32 << 16;
            float direct_sink = 0.0f;
            if (enable_sink != 0) {
                direct_sink = sinks[cta_rank * 64 + my_row_1];
            }
            int correction_tile_cursor = 0;
            unsigned int _phase_o_full_0 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_1 = cluster_id; work_idx_1 < total_work_items; work_idx_1 += num_clusters) {
                int batch_idx_1 = 0;
                int split_idx_1 = 0;
                unsigned int pair_idx_2 = (unsigned int)work_idx_1 / (unsigned int)q_len;
                unsigned int q_tok_2 = (unsigned int)work_idx_1 % (unsigned int)q_len;
                unsigned int req_2 = pair_idx_2 / (unsigned int)num_split;
                split_idx_1 = (int)(pair_idx_2 % (unsigned int)num_split);
                batch_idx_1 = (int)(req_2 * (unsigned int)q_len + q_tok_2);
                int drp_request_1 = 0;
                int seqlen_kv_b_1 = 0;
                drp_request_1 = (int)((unsigned int)batch_idx_1 / (unsigned int)q_len);
                seqlen_kv_b_1 = seq_lens_kv[drp_request_1] - q_len + (int)((unsigned int)batch_idx_1 % (unsigned int)q_len) + 1;
                int _min_1_1 = ((seqlen_kv_b_1) < (max_pages_per_seq << 5 + page_shift) ? (seqlen_kv_b_1) : (max_pages_per_seq << 5 + page_shift));
                int _max_0_2 = ((_min_1_1) > (0) ? (_min_1_1) : (0));
                seqlen_kv_b_1 = _max_0_2;
                int total_kv_tiles_1 = (seqlen_kv_b_1 + 128 - 1) / 128;
                int tiles_per_split_1 = (total_kv_tiles_1 + num_split - 1) / num_split;
                int start_tile_1 = split_idx_1 * tiles_per_split_1;
                int end_tile_raw_1 = start_tile_1 + tiles_per_split_1;
                int end_tile_1 = ((end_tile_raw_1 < total_kv_tiles_1) ? end_tile_raw_1 : total_kv_tiles_1);
                int num_kv_tiles_1 = end_tile_1 - start_tile_1;
                if (num_kv_tiles_1 <= 0) {
                    int empty_head = cta_rank * 64 + my_row_1;
                    int empty_stat = (batch_idx_1 * 128 + empty_head) * num_split + split_idx_1;
                    alignas(8) float zero_o[16];
                    #pragma unroll
                    for (int z = 0; z < 16; z++) {
                        zero_o[z] = 0.0f;
                    }
                    #pragma unroll
                    for (int acc_stage = 0; acc_stage < 2; acc_stage++) {
                        #pragma unroll
                        for (int vs_local = 0; vs_local < 2; vs_local++) {
                            #pragma unroll
                            for (int c = 0; c < 64; c += 16) {
                                alignas(8) unsigned int _packed_0[8];
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 0], zero_o[_lp*2+1 + 0]));
                                    _packed_0[_lp] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 2], zero_o[_lp*2+1 + 2]));
                                    _packed_0[_lp + 1] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 4], zero_o[_lp*2+1 + 4]));
                                    _packed_0[_lp + 2] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 6], zero_o[_lp*2+1 + 6]));
                                    _packed_0[_lp + 3] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 8], zero_o[_lp*2+1 + 8]));
                                    _packed_0[_lp + 4] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 10], zero_o[_lp*2+1 + 10]));
                                    _packed_0[_lp + 5] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 12], zero_o[_lp*2+1 + 12]));
                                    _packed_0[_lp + 6] = *(uint32_t*)&_bf2;
                                }
                                #pragma unroll
                                for (int _lp = 0; _lp < 1; _lp++) {
                                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(zero_o[_lp*2 + 14], zero_o[_lp*2+1 + 14]));
                                    _packed_0[_lp + 7] = *(uint32_t*)&_bf2;
                                }
                                reinterpret_cast<int4*>(O + (empty_stat * 512 + (acc_stage * 2 * 2 + n_half_1 * 2 + vs_local) * 64 + c))[0] = reinterpret_cast<int4*>(_packed_0)[0];
                                reinterpret_cast<int4*>(O + (empty_stat * 512 + (acc_stage * 2 * 2 + n_half_1 * 2 + vs_local) * 64 + c + 8))[0] = reinterpret_cast<int4*>(_packed_0 + (4))[0];
                            }
                        }
                    }
                    continue;
                }
                float final_sum_val = 0.0f;
                float final_max_val = -CUDART_INF_F;
                #pragma unroll 1
                for (int tile_1 = 0; tile_1 < num_kv_tiles_1; tile_1++) {
                    int pipeline_tile_1 = correction_tile_cursor + tile_1;
                    int phase_1 = pipeline_tile_1 % 2;
                    int _stage_stats = (int)((unsigned int)(correction_tile_cursor + tile_1) % 2);
                    int _parity_stats = (int)((unsigned int)(correction_tile_cursor + tile_1) / 2 % 2);
                    mbarrier_wait(stats_addr + (_stage_stats) * 8, _parity_stats);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int meta_addr_1 = taddr + 384 + (unsigned int)(phase_1 * 8) + (unsigned int)(n_half_1 * 4) + (unsigned int)corr_row;
                    alignas(8) float _tmem_load_1[4];
                    tmem_ld_x4(&_tmem_load_1[0], meta_addr_1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;");
                    final_sum_val = _tmem_load_1[0];
                    final_max_val = _tmem_load_1[1];
                    float acc_scale_1 = _tmem_load_1[2];
                    float no_correction_1 = _tmem_load_1[3];
                    if (tile_1 > 0) {
                        mbarrier_wait(o_full_addr, _phase_o_full_0);
                        _phase_o_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                    }
                    if (tile_1 > 0) {
                        int skip_correction = __all_sync(0xFFFFFFFF, no_correction_1 == 1.0f);
                        if (skip_correction == 0) {
                            #pragma unroll
                            for (int vs_local_1 = 0; vs_local_1 < 2; vs_local_1++) {
                                #pragma unroll
                                for (int acc_stage_1 = 0; acc_stage_1 < 2; acc_stage_1++) {
                                    int o_base = taddr + 128 + (unsigned int)(acc_stage_1 * 128) + (unsigned int)(vs_local_1 * 64) + (unsigned int)corr_row;
                                    #pragma unroll
                                    for (int c_1 = 0; c_1 < 64; c_1 += 32) {
                                        alignas(8) float _tmem_load_2[32];
                                        asm volatile(
                                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                            : "=f"(_tmem_load_2[0]), "=f"(_tmem_load_2[1]), "=f"(_tmem_load_2[2]), "=f"(_tmem_load_2[3]), "=f"(_tmem_load_2[4]), "=f"(_tmem_load_2[5]), "=f"(_tmem_load_2[6]), "=f"(_tmem_load_2[7]), "=f"(_tmem_load_2[8]), "=f"(_tmem_load_2[9]), "=f"(_tmem_load_2[10]), "=f"(_tmem_load_2[11]), "=f"(_tmem_load_2[12]), "=f"(_tmem_load_2[13]), "=f"(_tmem_load_2[14]), "=f"(_tmem_load_2[15]), "=f"(_tmem_load_2[16]), "=f"(_tmem_load_2[17]), "=f"(_tmem_load_2[18]), "=f"(_tmem_load_2[19]), "=f"(_tmem_load_2[20]), "=f"(_tmem_load_2[21]), "=f"(_tmem_load_2[22]), "=f"(_tmem_load_2[23]), "=f"(_tmem_load_2[24]), "=f"(_tmem_load_2[25]), "=f"(_tmem_load_2[26]), "=f"(_tmem_load_2[27]), "=f"(_tmem_load_2[28]), "=f"(_tmem_load_2[29]), "=f"(_tmem_load_2[30]), "=f"(_tmem_load_2[31])
                                            : "r"(o_base + c_1));
                                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                                        const float2 _scale2_2 = {acc_scale_1, acc_scale_1};
                                        #pragma unroll
                                        for (int _ls = 0; _ls < 16; _ls++)
                                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_2)[_ls], _scale2_2);
                                        tmem_st_x32_f32(o_base + c_1, _tmem_load_2);
                                    }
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
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(stats_empty_addr + ((int)((unsigned int)(correction_tile_cursor + tile_1) % 2)) * 8);
                }
                const int epilogue_exchange_idx = n_half_1 * 64 + my_row_1;
                smem_epilogue_exchange[epilogue_exchange_idx] = final_sum_val;
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                final_sum_val = final_sum_val + smem_epilogue_exchange[epilogue_exchange_idx ^ 64];
                asm volatile("barrier.sync 3, 128;" ::: "memory");
                float inv_sum = approx_rcp(final_sum_val);
                int head_idx = cta_rank * 64 + my_row_1;
                int stat_offset = (batch_idx_1 * 128 + head_idx) * num_split + split_idx_1;
                float _log2_3;
                asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_3) : "f"(final_sum_val));
                float lse_log2 = __fmaf_rn(final_max_val, softmax_scale_log2, _log2_3);
                float direct_sink_scale = 1.0f;
                if (enable_sink != 0) {
                    float _exp2_5 = approx_exp2(__fmaf_rn(direct_sink, 1.442695f, -lse_log2));
                    float _rcp_4 = approx_rcp(1.0f + _exp2_5);
                    direct_sink_scale = _rcp_4;
                }
                mbarrier_wait(o_full_addr, _phase_o_full_0);
                _phase_o_full_0 ^= 1;
                asm volatile("tcgen05.fence::after_thread_sync;");
                int o_offset = stat_offset * 512;
                int stage_last = (((unsigned int)work_idx_1 + (unsigned int)num_clusters >= (unsigned int)total_work_items) ? 1 : 0);
                float output_scale = bmm2_scale;
                if (enable_sink != 0) {
                    output_scale = output_scale * direct_sink_scale;
                }
                unsigned int stage_base = smem_ostage_addr + (unsigned int)(my_row_1 * 1040 + n_half_1 * 256);
                float stage_o_scale = inv_sum * output_scale;
                if (stage_last != 0) {
                    #pragma unroll
                    for (int acc_stage_2 = 0; acc_stage_2 < 2; acc_stage_2++) {
                        #pragma unroll
                        for (int vs_local_2 = 0; vs_local_2 < 2; vs_local_2++) {
                            int logical_vs = acc_stage_2 * 2 * 2 + n_half_1 * 2 + vs_local_2;
                            int o_base_epi = taddr + 128 + (unsigned int)(acc_stage_2 * 128) + (unsigned int)(vs_local_2 * 64) + (unsigned int)corr_row;
                            #pragma unroll
                            for (int c_2 = 0; c_2 < 64; c_2 += 32) {
                                alignas(8) float _tmem_load_3[32];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                    : "=f"(_tmem_load_3[0]), "=f"(_tmem_load_3[1]), "=f"(_tmem_load_3[2]), "=f"(_tmem_load_3[3]), "=f"(_tmem_load_3[4]), "=f"(_tmem_load_3[5]), "=f"(_tmem_load_3[6]), "=f"(_tmem_load_3[7]), "=f"(_tmem_load_3[8]), "=f"(_tmem_load_3[9]), "=f"(_tmem_load_3[10]), "=f"(_tmem_load_3[11]), "=f"(_tmem_load_3[12]), "=f"(_tmem_load_3[13]), "=f"(_tmem_load_3[14]), "=f"(_tmem_load_3[15]), "=f"(_tmem_load_3[16]), "=f"(_tmem_load_3[17]), "=f"(_tmem_load_3[18]), "=f"(_tmem_load_3[19]), "=f"(_tmem_load_3[20]), "=f"(_tmem_load_3[21]), "=f"(_tmem_load_3[22]), "=f"(_tmem_load_3[23]), "=f"(_tmem_load_3[24]), "=f"(_tmem_load_3[25]), "=f"(_tmem_load_3[26]), "=f"(_tmem_load_3[27]), "=f"(_tmem_load_3[28]), "=f"(_tmem_load_3[29]), "=f"(_tmem_load_3[30]), "=f"(_tmem_load_3[31])
                                    : "r"(o_base_epi + c_2));
                                int gmem_base = o_offset + logical_vs * 64 + c_2;
                                #pragma unroll
                                for (int j = 0; j < 32; j += 16) {
                                    alignas(8) float _scaled_0[16];
                                    const float2 _scale2_6 = {stage_o_scale, stage_o_scale};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 8; _ls++)
                                        reinterpret_cast<float2*>(_scaled_0)[_ls] = mul_f32x2_rn_noftz(reinterpret_cast<float2*>((_tmem_load_3 + j))[_ls], _scale2_6);
                                    alignas(8) unsigned int _packed_1[8];
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 0], _scaled_0[_lp*2+1 + 0]));
                                        _packed_1[_lp] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 2], _scaled_0[_lp*2+1 + 2]));
                                        _packed_1[_lp + 1] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 4], _scaled_0[_lp*2+1 + 4]));
                                        _packed_1[_lp + 2] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 6], _scaled_0[_lp*2+1 + 6]));
                                        _packed_1[_lp + 3] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 8], _scaled_0[_lp*2+1 + 8]));
                                        _packed_1[_lp + 4] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 10], _scaled_0[_lp*2+1 + 10]));
                                        _packed_1[_lp + 5] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 12], _scaled_0[_lp*2+1 + 12]));
                                        _packed_1[_lp + 6] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0[_lp*2 + 14], _scaled_0[_lp*2+1 + 14]));
                                        _packed_1[_lp + 7] = *(uint32_t*)&_bf2;
                                    }
                                    int stage_off_0 = acc_stage_2 * 512 + vs_local_2 * 128 + (c_2 + j) * 2;
                                    stage_off_0 = stage_off_0 ^ vs_local_2 * 16;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(stage_base + (unsigned int)stage_off_0), "r"(_packed_1[0]), "r"(_packed_1[1]), "r"(_packed_1[2]), "r"(_packed_1[3]) : "memory");
                                    int stage_off_1 = acc_stage_2 * 512 + vs_local_2 * 128 + (c_2 + j) * 2 + 16;
                                    stage_off_1 = stage_off_1 ^ vs_local_2 * 16;
                                    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(stage_base + (unsigned int)stage_off_1), "r"(_packed_1[4]), "r"(_packed_1[5]), "r"(_packed_1[6]), "r"(_packed_1[7]) : "memory");
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int acc_stage_3 = 0; acc_stage_3 < 2; acc_stage_3++) {
                        #pragma unroll
                        for (int vs_local_3 = 0; vs_local_3 < 2; vs_local_3++) {
                            int logical_vs_1 = acc_stage_3 * 2 * 2 + n_half_1 * 2 + vs_local_3;
                            int o_base_epi_1 = taddr + 128 + (unsigned int)(acc_stage_3 * 128) + (unsigned int)(vs_local_3 * 64) + (unsigned int)corr_row;
                            #pragma unroll
                            for (int c_3 = 0; c_3 < 64; c_3 += 32) {
                                alignas(8) float _tmem_load_3_1[32];
                                asm volatile(
                                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                                    : "=f"(_tmem_load_3_1[0]), "=f"(_tmem_load_3_1[1]), "=f"(_tmem_load_3_1[2]), "=f"(_tmem_load_3_1[3]), "=f"(_tmem_load_3_1[4]), "=f"(_tmem_load_3_1[5]), "=f"(_tmem_load_3_1[6]), "=f"(_tmem_load_3_1[7]), "=f"(_tmem_load_3_1[8]), "=f"(_tmem_load_3_1[9]), "=f"(_tmem_load_3_1[10]), "=f"(_tmem_load_3_1[11]), "=f"(_tmem_load_3_1[12]), "=f"(_tmem_load_3_1[13]), "=f"(_tmem_load_3_1[14]), "=f"(_tmem_load_3_1[15]), "=f"(_tmem_load_3_1[16]), "=f"(_tmem_load_3_1[17]), "=f"(_tmem_load_3_1[18]), "=f"(_tmem_load_3_1[19]), "=f"(_tmem_load_3_1[20]), "=f"(_tmem_load_3_1[21]), "=f"(_tmem_load_3_1[22]), "=f"(_tmem_load_3_1[23]), "=f"(_tmem_load_3_1[24]), "=f"(_tmem_load_3_1[25]), "=f"(_tmem_load_3_1[26]), "=f"(_tmem_load_3_1[27]), "=f"(_tmem_load_3_1[28]), "=f"(_tmem_load_3_1[29]), "=f"(_tmem_load_3_1[30]), "=f"(_tmem_load_3_1[31])
                                    : "r"(o_base_epi_1 + c_3));
                                int gmem_base_1 = o_offset + logical_vs_1 * 64 + c_3;
                                #pragma unroll
                                for (int j_1 = 0; j_1 < 32; j_1 += 16) {
                                    alignas(8) float _scaled_0_1[16];
                                    const float2 _scale2_7 = {stage_o_scale, stage_o_scale};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 8; _ls++)
                                        reinterpret_cast<float2*>(_scaled_0_1)[_ls] = mul_f32x2_rn_noftz(reinterpret_cast<float2*>((_tmem_load_3_1 + j_1))[_ls], _scale2_7);
                                    alignas(8) unsigned int _packed_1_1[8];
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 0], _scaled_0_1[_lp*2+1 + 0]));
                                        _packed_1_1[_lp] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 2], _scaled_0_1[_lp*2+1 + 2]));
                                        _packed_1_1[_lp + 1] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 4], _scaled_0_1[_lp*2+1 + 4]));
                                        _packed_1_1[_lp + 2] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 6], _scaled_0_1[_lp*2+1 + 6]));
                                        _packed_1_1[_lp + 3] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 8], _scaled_0_1[_lp*2+1 + 8]));
                                        _packed_1_1[_lp + 4] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 10], _scaled_0_1[_lp*2+1 + 10]));
                                        _packed_1_1[_lp + 5] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 12], _scaled_0_1[_lp*2+1 + 12]));
                                        _packed_1_1[_lp + 6] = *(uint32_t*)&_bf2;
                                    }
                                    #pragma unroll
                                    for (int _lp = 0; _lp < 1; _lp++) {
                                        __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_scaled_0_1[_lp*2 + 14], _scaled_0_1[_lp*2+1 + 14]));
                                        _packed_1_1[_lp + 7] = *(uint32_t*)&_bf2;
                                    }
                                    {
                                        const unsigned* _raw_stv8_8 = reinterpret_cast<const unsigned*>(_packed_1_1);
                                        asm volatile(
                                            "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                            :: "l"((void*)(O + (gmem_base_1 + j_1))), "r"(_raw_stv8_8[0]), "r"(_raw_stv8_8[1]), "r"(_raw_stv8_8[2]), "r"(_raw_stv8_8[3]), "r"(_raw_stv8_8[4]), "r"(_raw_stv8_8[5]), "r"(_raw_stv8_8[6]), "r"(_raw_stv8_8[7]) : "memory");
                                    }
                                }
                            }
                        }
                    }
                }
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                correction_tile_cursor += num_kv_tiles_1;
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(o_empty_addr), "r"(0) : "memory");
                if (stage_last != 0) {
                    asm volatile("barrier.sync 4, 128;" ::: "memory");
                    int stage_row_base = warp % 4 * 16;
                    int stage_o_row0 = ((batch_idx_1 * 128 + cta_rank * 64 + stage_row_base) * num_split + split_idx_1) * 512;
                    int stage_o_step = num_split * 512;
                    int stage_swap = lane >> 2 & 1;
                    int stage_lo = (lane * 2 ^ stage_swap) * 16;
                    int stage_hi = (lane * 2 + 1 ^ stage_swap) * 16;
                    #pragma unroll
                    for (int i_1 = 0; i_1 < 16; i_1++) {
                        int stage_row = stage_row_base + i_1;
                        unsigned int stage_addr = smem_ostage_addr + (unsigned int)(stage_row * 1040);
                        alignas(8) unsigned int _staged[8];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&_staged[0])), "=r"(*reinterpret_cast<uint32_t*>(&_staged[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&_staged[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&_staged[(0) + 3]))
                            : "r"(stage_addr + (unsigned int)stage_lo));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&_staged[4])), "=r"(*reinterpret_cast<uint32_t*>(&_staged[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&_staged[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&_staged[(4) + 3]))
                            : "r"(stage_addr + (unsigned int)stage_hi));
                        {
                            const unsigned* _raw_stv8_9 = reinterpret_cast<const unsigned*>(_staged);
                            asm volatile(
                                "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                :: "l"((void*)(O + (stage_o_row0 + i_1 * stage_o_step + lane * 16))), "r"(_raw_stv8_9[0]), "r"(_raw_stv8_9[1]), "r"(_raw_stv8_9[2]), "r"(_raw_stv8_9[3]), "r"(_raw_stv8_9[4]), "r"(_raw_stv8_9[5]), "r"(_raw_stv8_9[6]), "r"(_raw_stv8_9[7]) : "memory");
                        }
                    }
                }
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        }
    }
    // ---- Role: mma_warp ----
    if (warp == 8) {
        { // mma_warp_main
            const int wg2_dummy = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            unsigned int mma_kv_stage = 0;
            int mma_tile_cursor = 0;
            unsigned int _phase_q_full_0 = 0;
            unsigned int _phase_kv_full = 0;
            unsigned int _phase_o_empty_0 = 1;
            #pragma unroll 1
            for (unsigned int work_idx_2 = cluster_id; work_idx_2 < total_work_items; work_idx_2 += num_clusters) {
                int batch_idx_2 = 0;
                int split_idx_2 = 0;
                unsigned int pair_idx_3 = (unsigned int)work_idx_2 / (unsigned int)q_len;
                unsigned int q_tok_3 = (unsigned int)work_idx_2 % (unsigned int)q_len;
                unsigned int req_3 = pair_idx_3 / (unsigned int)num_split;
                split_idx_2 = (int)(pair_idx_3 % (unsigned int)num_split);
                batch_idx_2 = (int)(req_3 * (unsigned int)q_len + q_tok_3);
                int drp_request_2 = 0;
                int seqlen_kv_b_2 = 0;
                drp_request_2 = (int)((unsigned int)batch_idx_2 / (unsigned int)q_len);
                seqlen_kv_b_2 = seq_lens_kv[drp_request_2] - q_len + (int)((unsigned int)batch_idx_2 % (unsigned int)q_len) + 1;
                int _min_1_2 = ((seqlen_kv_b_2) < (max_pages_per_seq << 5 + page_shift) ? (seqlen_kv_b_2) : (max_pages_per_seq << 5 + page_shift));
                int _max_0_3 = ((_min_1_2) > (0) ? (_min_1_2) : (0));
                seqlen_kv_b_2 = _max_0_3;
                int total_kv_tiles_2 = (seqlen_kv_b_2 + 128 - 1) / 128;
                int tiles_per_split_2 = (total_kv_tiles_2 + num_split - 1) / num_split;
                int start_tile_2 = split_idx_2 * tiles_per_split_2;
                int end_tile_raw_2 = start_tile_2 + tiles_per_split_2;
                int end_tile_2 = ((end_tile_raw_2 < total_kv_tiles_2) ? end_tile_raw_2 : total_kv_tiles_2);
                int num_kv_tiles_2 = end_tile_2 - start_tile_2;
                if (num_kv_tiles_2 <= 0) {
                    continue;
                }
                if (cta_rank == 0) {
                    mbarrier_wait(q_full_addr, _phase_q_full_0);
                    _phase_q_full_0 ^= 1;
                    int first_pv = 1;
                    #pragma unroll 1
                    for (int tile_2 = 0; tile_2 < num_kv_tiles_2; tile_2++) {
                        int pipeline_tile_2 = mma_tile_cursor + tile_2;
                        int phase_2 = pipeline_tile_2 % 2;
                        int _stage_s_empty = (int)((unsigned int)(mma_tile_cursor + tile_2) % 2);
                        int _parity_s_empty = (int)((unsigned int)(mma_tile_cursor + tile_2) / 2 % 2) ^ 1;
                        mbarrier_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                        int score_col = ((phase_2 != 0) ? 64 : 0);
                        #pragma unroll
                        for (int n = 0; n < 8; n++) {
                            mbarrier_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int _mma_a_lo_0 = (((smem_q_addr) >> 4) & 0x3FFF) + (n) * 512;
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
                    :: "r"(_mma_a_lo_0), "r"(_mma_b_lo_0), "r"((tmem_tmem_scratch + (score_col))), "r"(((n == 0) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                            mma_kv_stage += 1;
                            if (mma_kv_stage == 17) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                        }
                        mbarrier_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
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
                        elect_commit_cg2_multicast(s_full_addr + ((int)((unsigned int)(mma_tile_cursor + tile_2) % 2)) * 8, (uint16_t)(3));
                        mma_kv_stage += 1;
                        if (mma_kv_stage == 17) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                        if (tile_2 > 0) {
                            int prev_pipeline_tile = pipeline_tile_2 - 1;
                            int prev_phase = prev_pipeline_tile % 2;
                            mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                            _phase_o_empty_0 ^= 1;
                            int _parity_p_full = (int)((unsigned int)(mma_tile_cursor + tile_2 - 1) % 2);
                            mbarrier_wait(p_full_addr, _parity_p_full);
                            #pragma unroll
                            for (int ps_1 = 0; ps_1 < 4; ps_1++) {
                                int p_stage_1 = ps_1;
                                #pragma unroll
                                for (int acc_stage_4 = 0; acc_stage_4 < 2; acc_stage_4++) {
                                    mbarrier_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                                    asm volatile("tcgen05.fence::after_thread_sync;");
                                    int output_col = 128 + acc_stage_4 * 128;
                                    int _mma_a_lo_2 = (((smem_p_addr) >> 4) & 0x3FFF) + (p_stage_1) * 256;
                                    int _mma_b_lo_2 = ((((smem_v_addr) >> 4) & 0x3FFF) | 0x1000000) + (mma_kv_stage) * 512;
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
                    :: "r"(_mma_a_lo_2), "r"(_mma_b_lo_2), "r"((tmem_tmem_scratch + (output_col))), "r"(((((ps_1 == 0) ? first_pv : 0)) ? 0 : 1)) : "memory");
                                    elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                                    mma_kv_stage += 1;
                                    if (mma_kv_stage == 17) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                                }
                            }
                            first_pv = 0;
                            elect_commit_cg2_multicast(p_empty_addr, (uint16_t)(3));
                            elect_commit_cg2_multicast(o_full_addr, (uint16_t)(3));
                        }
                    }
                    mma_tile_cursor += num_kv_tiles_2;
                    int last_pipeline_tile = mma_tile_cursor - 1;
                    int last_phase = last_pipeline_tile % 2;
                    mbarrier_wait(o_empty_addr, _phase_o_empty_0);
                    _phase_o_empty_0 ^= 1;
                    int _parity_p_full_1 = (int)((unsigned int)(mma_tile_cursor - 1) % 2);
                    mbarrier_wait(p_full_addr, _parity_p_full_1);
                    #pragma unroll
                    for (int ps_2 = 0; ps_2 < 4; ps_2++) {
                        int p_stage_last = ps_2;
                        #pragma unroll
                        for (int acc_stage_5 = 0; acc_stage_5 < 2; acc_stage_5++) {
                            mbarrier_wait(kv_full_addr + (mma_kv_stage) * 8, _phase_kv_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int output_col_d = 128 + acc_stage_5 * 128;
                            int _mma_a_lo_3 = (((smem_p_addr) >> 4) & 0x3FFF) + (p_stage_last) * 256;
                            int _mma_b_lo_3 = ((((smem_v_addr) >> 4) & 0x3FFF) | 0x1000000) + (mma_kv_stage) * 512;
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
                    :: "r"(_mma_a_lo_3), "r"(_mma_b_lo_3), "r"((tmem_tmem_scratch + (output_col_d))), "r"(((((ps_2 == 0) ? first_pv : 0)) ? 0 : 1)) : "memory");
                            elect_commit_cg2_multicast(kv_empty_addr + (mma_kv_stage) * 8, (uint16_t)(3));
                            mma_kv_stage += 1;
                            if (mma_kv_stage == 17) { mma_kv_stage = 0; _phase_kv_full ^= 1; }
                        }
                    }
                    elect_commit_cg2_multicast(p_empty_addr, (uint16_t)(3));
                    elect_commit_cg2_multicast(o_full_addr, (uint16_t)(3));
                    elect_commit_cg2_multicast(q_empty_addr, (uint16_t)(3));
                }
            }
            if (cta_rank == 0) {
                int tail_tile_1_0 = mma_tile_cursor;
                int _stage_s_empty_1 = (int)((unsigned int)mma_tile_cursor % 2);
                int _parity_s_empty_1 = (int)((unsigned int)mma_tile_cursor / 2 % 2) ^ 1;
                mbarrier_wait(s_empty_addr + (_stage_s_empty_1) * 8, _parity_s_empty_1);
                int tail_tile_1_1 = mma_tile_cursor + 1;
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
    }
    // ---- Role: load_warp ----
    if (warp == 9) {
        { // load_warp_main
            const int wg2_dummy_1 = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            unsigned int load_kv_stage = 0;
            unsigned int _phase_q_empty_0 = 1;
            unsigned int _phase_kv_empty = 1;
            #pragma unroll 1
            for (unsigned int work_idx_3 = cluster_id; work_idx_3 < total_work_items; work_idx_3 += num_clusters) {
                int batch_idx_3 = 0;
                int split_idx_3 = 0;
                unsigned int pair_idx_4 = (unsigned int)work_idx_3 / (unsigned int)q_len;
                unsigned int q_tok_4 = (unsigned int)work_idx_3 % (unsigned int)q_len;
                unsigned int req_4 = pair_idx_4 / (unsigned int)num_split;
                split_idx_3 = (int)(pair_idx_4 % (unsigned int)num_split);
                batch_idx_3 = (int)(req_4 * (unsigned int)q_len + q_tok_4);
                int drp_request_3 = 0;
                int seqlen_kv_b_3 = 0;
                drp_request_3 = (int)((unsigned int)batch_idx_3 / (unsigned int)q_len);
                seqlen_kv_b_3 = seq_lens_kv[drp_request_3] - q_len + (int)((unsigned int)batch_idx_3 % (unsigned int)q_len) + 1;
                int _min_1_3 = ((seqlen_kv_b_3) < (max_pages_per_seq << 5 + page_shift) ? (seqlen_kv_b_3) : (max_pages_per_seq << 5 + page_shift));
                int _max_0_4 = ((_min_1_3) > (0) ? (_min_1_3) : (0));
                seqlen_kv_b_3 = _max_0_4;
                int total_kv_tiles_3 = (seqlen_kv_b_3 + 128 - 1) / 128;
                int tiles_per_split_3 = (total_kv_tiles_3 + num_split - 1) / num_split;
                int start_tile_3 = split_idx_3 * tiles_per_split_3;
                int end_tile_raw_3 = start_tile_3 + tiles_per_split_3;
                int end_tile_3 = ((end_tile_raw_3 < total_kv_tiles_3) ? end_tile_raw_3 : total_kv_tiles_3);
                int num_kv_tiles_3 = end_tile_3 - start_tile_3;
                int pt_base = drp_request_3 * max_pages_per_seq;
                int q_row_global = batch_idx_3 * 128 + cta_rank * 64;
                if (num_kv_tiles_3 <= 0) {
                    continue;
                }
                int k0_page_base = pt_base + 4 * start_tile_3 + 2 * cta_rank;
                int _min_2 = ((k0_page_base - pt_base >> page_shift) < (max_pages_per_seq - 1) ? (k0_page_base - pt_base >> page_shift) : (max_pages_per_seq - 1));
                int pg_k00 = ((k0_page_base - pt_base >> page_shift < max_pages_per_seq) ? page_table[pt_base + _min_2] * (1 << page_shift) + (k0_page_base - pt_base & (1 << page_shift) - 1) : -1);
                int _min_3 = ((k0_page_base + 1 - pt_base >> page_shift) < (max_pages_per_seq - 1) ? (k0_page_base + 1 - pt_base >> page_shift) : (max_pages_per_seq - 1));
                int pg_k01 = ((k0_page_base + 1 - pt_base >> page_shift < max_pages_per_seq) ? page_table[pt_base + _min_3] * (1 << page_shift) + (k0_page_base + 1 - pt_base & (1 << page_shift) - 1) : -1);
                mbarrier_wait(q_empty_addr, _phase_q_empty_0);
                _phase_q_empty_0 ^= 1;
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
                #pragma unroll
                for (int n_1 = 0; n_1 < 8; n_1++) {
                    mbarrier_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                    if (cta_rank == 0) {
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        }
                    }
                    if (elect_sync()) {
                        int dst = smem_kv_addr + load_kv_stage * 8192;
                        tma_4d_gmem2smem_cta2(dst, (&tmap_k_nope), 0, 0, n_1, pg_k00, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        tma_4d_gmem2smem_cta2(dst + 4096, (&tmap_k_nope), 0, 0, n_1, pg_k01, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                    }
                    load_kv_stage += 1;
                    if (load_kv_stage == 17) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                }
                mbarrier_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                if (cta_rank == 0) {
                    if (elect_sync()) {
                        asm volatile(
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                            :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                    }
                }
                if (elect_sync()) {
                    int dst_r = smem_kv_addr + load_kv_stage * 8192;
                    tma_4d_gmem2smem_cta2(dst_r, (&tmap_k_rope), 0, 0, 8, pg_k00, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                    tma_4d_gmem2smem_cta2(dst_r + 4096, (&tmap_k_rope), 0, 0, 8, pg_k01, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                }
                load_kv_stage += 1;
                if (load_kv_stage == 17) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                #pragma unroll 1
                for (int tile_3 = 1; tile_3 < num_kv_tiles_3; tile_3++) {
                    int abs_tile_k = start_tile_3 + tile_3;
                    int k_page_base = pt_base + 4 * abs_tile_k + 2 * cta_rank;
                    int _min_4 = ((k_page_base - pt_base >> page_shift) < (max_pages_per_seq - 1) ? (k_page_base - pt_base >> page_shift) : (max_pages_per_seq - 1));
                    int pg_k0 = ((k_page_base - pt_base >> page_shift < max_pages_per_seq) ? page_table[pt_base + _min_4] * (1 << page_shift) + (k_page_base - pt_base & (1 << page_shift) - 1) : -1);
                    int _min_5 = ((k_page_base + 1 - pt_base >> page_shift) < (max_pages_per_seq - 1) ? (k_page_base + 1 - pt_base >> page_shift) : (max_pages_per_seq - 1));
                    int pg_k1 = ((k_page_base + 1 - pt_base >> page_shift < max_pages_per_seq) ? page_table[pt_base + _min_5] * (1 << page_shift) + (k_page_base + 1 - pt_base & (1 << page_shift) - 1) : -1);
                    #pragma unroll
                    for (int n_2 = 0; n_2 < 8; n_2++) {
                        mbarrier_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                        if (cta_rank == 0) {
                            if (elect_sync()) {
                                asm volatile(
                                    "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                    :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                            }
                        }
                        if (elect_sync()) {
                            int dst_k = smem_kv_addr + load_kv_stage * 8192;
                            tma_4d_gmem2smem_cta2(dst_k, (&tmap_k_nope), 0, 0, n_2, pg_k0, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                            tma_4d_gmem2smem_cta2(dst_k + 4096, (&tmap_k_nope), 0, 0, n_2, pg_k1, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        }
                        load_kv_stage += 1;
                        if (load_kv_stage == 17) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                    }
                    mbarrier_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                    if (cta_rank == 0) {
                        if (elect_sync()) {
                            asm volatile(
                                "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                        }
                    }
                    if (elect_sync()) {
                        int dst_kr = smem_kv_addr + load_kv_stage * 8192;
                        tma_4d_gmem2smem_cta2(dst_kr, (&tmap_k_rope), 0, 0, 8, pg_k0, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        tma_4d_gmem2smem_cta2(dst_kr + 4096, (&tmap_k_rope), 0, 0, 8, pg_k1, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                    }
                    load_kv_stage += 1;
                    if (load_kv_stage == 17) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                    int abs_tile_v = start_tile_3 + tile_3 - 1;
                    #pragma unroll
                    for (int ps_3 = 0; ps_3 < 4; ps_3++) {
                        int _min_6 = ((pt_base + 4 * abs_tile_v + ps_3 - pt_base >> page_shift) < (max_pages_per_seq - 1) ? (pt_base + 4 * abs_tile_v + ps_3 - pt_base >> page_shift) : (max_pages_per_seq - 1));
                        int pg_v = ((pt_base + 4 * abs_tile_v + ps_3 - pt_base >> page_shift < max_pages_per_seq) ? page_table[pt_base + _min_6] * (1 << page_shift) + (pt_base + 4 * abs_tile_v + ps_3 - pt_base & (1 << page_shift) - 1) : -1);
                        #pragma unroll
                        for (int acc_stage_6 = 0; acc_stage_6 < 2; acc_stage_6++) {
                            int v_group = acc_stage_6 * 4 + cta_rank * 2;
                            mbarrier_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                            if (cta_rank == 0) {
                                if (elect_sync()) {
                                    asm volatile(
                                        "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                        :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                                }
                            }
                            if (elect_sync()) {
                                int dst_v = smem_v_addr + load_kv_stage * 8192;
                                tma_4d_gmem2smem_cta2(dst_v, (&tmap_v), 0, 0, v_group, pg_v, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                                tma_4d_gmem2smem_cta2(dst_v + 4096, (&tmap_v), 0, 0, v_group + 1, pg_v, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                            }
                            load_kv_stage += 1;
                            if (load_kv_stage == 17) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                        }
                    }
                }
                int abs_tile_last = start_tile_3 + num_kv_tiles_3 - 1;
                #pragma unroll
                for (int ps_4 = 0; ps_4 < 4; ps_4++) {
                    int _min_7 = ((pt_base + 4 * abs_tile_last + ps_4 - pt_base >> page_shift) < (max_pages_per_seq - 1) ? (pt_base + 4 * abs_tile_last + ps_4 - pt_base >> page_shift) : (max_pages_per_seq - 1));
                    int pg_v_last = ((pt_base + 4 * abs_tile_last + ps_4 - pt_base >> page_shift < max_pages_per_seq) ? page_table[pt_base + _min_7] * (1 << page_shift) + (pt_base + 4 * abs_tile_last + ps_4 - pt_base & (1 << page_shift) - 1) : -1);
                    #pragma unroll
                    for (int acc_stage_7 = 0; acc_stage_7 < 2; acc_stage_7++) {
                        int v_group_last = acc_stage_7 * 4 + cta_rank * 2;
                        mbarrier_wait(kv_empty_addr + (load_kv_stage) * 8, _phase_kv_empty);
                        if (cta_rank == 0) {
                            if (elect_sync()) {
                                asm volatile(
                                    "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;"
                                    :: "r"((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF), "r"((uint32_t)(16384)) : "memory");
                            }
                        }
                        if (elect_sync()) {
                            int dst_vl = smem_v_addr + load_kv_stage * 8192;
                            tma_4d_gmem2smem_cta2(dst_vl, (&tmap_v), 0, 0, v_group_last, pg_v_last, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                            tma_4d_gmem2smem_cta2(dst_vl + 4096, (&tmap_v), 0, 0, v_group_last + 1, pg_v_last, ((kv_full_addr + (load_kv_stage) * 8) & 0xFEFFFFFF));
                        }
                        load_kv_stage += 1;
                        if (load_kv_stage == 17) { load_kv_stage = 0; _phase_kv_empty ^= 1; }
                    }
                }
            }
            mbarrier_wait(q_empty_addr, _phase_q_empty_0);
            _phase_q_empty_0 ^= 1;
        }
    }
    // ---- Role: empty0 ----
    if (warp == 10) {
        { // empty0_main
            const int wg2_dummy_2 = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            #pragma unroll 1
            for (unsigned int work_idx_4 = cluster_id; work_idx_4 < total_work_items; work_idx_4 += num_clusters) {
            }
        }
    }
    // ---- Role: empty1 ----
    if (warp == 11) {
        { // empty1_main
            const int wg2_dummy_3 = 0;
            asm volatile("griddepcontrol.wait;" ::: "memory");
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            #pragma unroll 1
            for (unsigned int work_idx_5 = cluster_id; work_idx_5 < total_work_items; work_idx_5 += num_clusters) {
            }
        }
    }

    // Cleanup
}

} // extern "C"
