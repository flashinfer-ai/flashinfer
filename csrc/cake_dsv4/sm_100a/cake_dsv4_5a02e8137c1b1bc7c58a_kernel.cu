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

#define CAKE_INF CUDART_INF_F
#define TMEM_NCOLS 512
#define TMEM_TMEM_SCRATCH_OFFSET 0
#define NUM_K_PIPE_STAGES 2
#define NUM_V_PIPE_STAGES 2
#define NUM_KV_PIPE_STAGES 1
#define NUM_INDEX_PIPE_STAGES 6
#define NUM_SOURCE_WORK_PIPE_STAGES 2
#define NUM_SOURCE_THROTTLE_PIPE_STAGES 2
#define SMEM_SMEM_Q_OFF 1024
#define SMEM_SMEM_Q_STAGE_BYTES 8192
#define SMEM_SMEM_Q_STRIDE 8192
#define SMEM_SMEM_KV_OFF 33792
#define SMEM_SMEM_KV_STAGE_BYTES 16384
#define SMEM_SMEM_KV_STRIDE 16384
#define SMEM_SMEM_V_OFF 33792
#define SMEM_SMEM_V_STAGE_BYTES 16384
#define SMEM_SMEM_V_STRIDE 16384
#define SMEM_SMEM_Q_FULL_OFF 1024
#define SMEM_SMEM_Q_FULL_STAGE_BYTES 32768
#define SMEM_SMEM_Q_FULL_STRIDE 32768
#define SMEM_SMEM_K_FULL_OFF 33792
#define SMEM_SMEM_K_FULL_STAGE_BYTES 65536
#define SMEM_SMEM_K_FULL_STRIDE 65536
#define SMEM_SMEM_V_FULL_OFF 33792
#define SMEM_SMEM_V_FULL_STAGE_BYTES 65536
#define SMEM_SMEM_V_FULL_STRIDE 65536
#define SMEM_SMEM_STATS_MAX_OFF 164864
#define SMEM_SMEM_STATS_MAX_STAGE_BYTES 1024
#define SMEM_SMEM_STATS_MAX_STRIDE 1024
#define SMEM_SMEM_STATS_SUM_OFF 165888
#define SMEM_SMEM_STATS_SUM_STAGE_BYTES 512
#define SMEM_SMEM_STATS_SUM_STRIDE 512
#define SMEM_SMEM_STATS_FINAL_MAX_OFF 166400
#define SMEM_SMEM_STATS_FINAL_MAX_STAGE_BYTES 512
#define SMEM_SMEM_STATS_FINAL_MAX_STRIDE 512
#define SMEM_SMEM_SOFTMAX_WARP_PAIR_EXCHANGE_OFF 166912
#define SMEM_SMEM_SOFTMAX_WARP_PAIR_EXCHANGE_STAGE_BYTES 1024
#define SMEM_SMEM_SOFTMAX_WARP_PAIR_EXCHANGE_STRIDE 1024
#define SMEM_SMEM_CORR_WARP_PAIR_EXCHANGE_OFF 167936
#define SMEM_SMEM_CORR_WARP_PAIR_EXCHANGE_STAGE_BYTES 512
#define SMEM_SMEM_CORR_WARP_PAIR_EXCHANGE_STRIDE 512
#define SMEM_SMEM_SPARSE_INDICES_OFF 168448
#define SMEM_SMEM_SPARSE_INDICES_STAGE_BYTES 1024
#define SMEM_SMEM_SPARSE_INDICES_STRIDE 1024
#define SMEM_SMEM_P_FP8_OFF 175104
#define SMEM_SMEM_P_FP8_STAGE_BYTES 8192
#define SMEM_SMEM_P_FP8_STRIDE 8192
#define SMEM_SMEM_ROW0_OFF 192512
#define SMEM_SMEM_ROW0_STAGE_BYTES 4096
#define SMEM_SMEM_ROW0_STRIDE 4096
#define SMEM_WORK_RESPONSE_OFF 191488
#define SMEM_WORK_RESPONSE_STAGE_BYTES 16
#define SMEM_WORK_RESPONSE_STRIDE 16
#define SMEM_TOTAL 196608
#define THREADS 512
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


__device__ __forceinline__ void tcgen05_mma_f8f6f4(
    int taddr, uint64_t a_desc, uint64_t b_desc,
    uint32_t i_desc, int enable_input_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(taddr), "l"(a_desc), "l"(b_desc),
           "r"(i_desc), "r"(enable_input_d)
         : "memory");
}



union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};

__device__ __forceinline__ void incr_smem_desc_lo(uint64_t& smem_desc, uint32_t offset) {
    MmaSmemDesc tmp;
    tmp.u64 = smem_desc;
    tmp.u32[0] += offset;
    smem_desc = tmp.u64;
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


__device__ __forceinline__ void tmem_ld_x4(float* dst, int tmem_addr) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32"
        " {%0, %1, %2, %3}, [%4];"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3])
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

__device__ __forceinline__ void mul_f32x2_noftz_inplace(float2* a, float2 b) {
    asm("mul.rn.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
}

__device__ __forceinline__ void add_f32x2_inplace(float2* a, float2 b) {
    asm("add.rn.ftz.f32x2 %0, %0, %1;"
        : "+l"(*(unsigned long long*)a) : "l"(*(unsigned long long*)&b));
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


__device__ __forceinline__ void tma_4d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int w, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3, %4, %5}], [%6];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y), "r"(z), "r"(w),
           "r"(mbar_addr) : "memory");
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



extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_cake_dsv4_5a02e8137c1b1bc7c58a(const __grid_constant__ CUtensorMap tmap_q, const __grid_constant__ CUtensorMap tmap_swa_kv, const __grid_constant__ CUtensorMap tmap_compressed_kv, const __grid_constant__ CUtensorMap tmap_swa_k, __nv_bfloat16* __restrict__ O, float* __restrict__ partial_lse, int* __restrict__ swa_indices, int* __restrict__ compressed_indices, int* __restrict__ sparse_topk_lens, int* __restrict__ seq_lens, int* __restrict__ cum_seq_lens_q, float* __restrict__ sinks, float* __restrict__ bmm1_scale, float* __restrict__ bmm2_scale, int num_heads, int swa_index_stride, int compressed_index_stride, int sparse_topk_lens_offset, int num_query_tokens, int sparse_topk, int has_sinks, int total_work_items, int ragged_query, int max_q_len, int batch_size)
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
    #define index_full_addr (mbar_base + 48)
    #define index_empty_addr (mbar_base + 96)
    #define s_full_addr (mbar_base + 144)
    #define p_full_addr (mbar_base + 160)
    #define split_pv_p_empty_addr (mbar_base + 176)
    #define s_empty_addr (mbar_base + 192)
    #define stats_addr (mbar_base + 208)
    #define sum_ready_addr (mbar_base + 224)
    #define source_sum_empty_addr (mbar_base + 232)
    #define o_empty_addr (mbar_base + 240)
    #define o_full_addr (mbar_base + 256)
    #define s_seeded_addr (mbar_base + 272)
    #define q_pair_ready_addr (mbar_base + 280)
    #define kv_pair_ready_addr (mbar_base + 288)
    #define pv_pair_ready_addr (mbar_base + 296)
    #define tmem_dealloc_addr (mbar_base + 312)
    #define tmem_dealloc_peer_addr (mbar_base + 320)
    #define source_work_full_addr (mbar_base + 328)
    #define source_work_empty_addr (mbar_base + 344)
    #define source_throttle_full_addr (mbar_base + 360)
    #define source_throttle_empty_addr (mbar_base + 376)
    #define row0_full_addr (mbar_base + 392)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 1;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 1;
    const unsigned int num_clusters = clusters_x * gridDim.y * gridDim.z;

    int cta_rank;
    asm volatile("mov.b32 %0, %%cluster_ctarank;" : "=r"(cta_rank));

    // Kernel setup ops
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_q_addr = smem + 1024;
    uint8_t* smem_kv = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int smem_kv_addr = smem + 33792;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int smem_v_addr = smem + 33792;
    uint8_t* smem_q_full = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_q_full_addr = smem + 1024;
    uint8_t* smem_k_full = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int smem_k_full_addr = smem + 33792;
    uint8_t* smem_v_full = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int smem_v_full_addr = smem + 33792;
    float* smem_stats_max = reinterpret_cast<float*>(smem_raw + 164864);
    const int smem_stats_max_addr = smem + 164864;
    float* smem_stats_sum = reinterpret_cast<float*>(smem_raw + 165888);
    const int smem_stats_sum_addr = smem + 165888;
    float* smem_stats_final_max = reinterpret_cast<float*>(smem_raw + 166400);
    const int smem_stats_final_max_addr = smem + 166400;
    float* smem_softmax_warp_pair_exchange = reinterpret_cast<float*>(smem_raw + 166912);
    const int smem_softmax_warp_pair_exchange_addr = smem + 166912;
    float* smem_corr_warp_pair_exchange = reinterpret_cast<float*>(smem_raw + 167936);
    const int smem_corr_warp_pair_exchange_addr = smem + 167936;
    int* smem_sparse_indices = reinterpret_cast<int*>(smem_raw + 168448);
    const int smem_sparse_indices_addr = smem + 168448;
    uint8_t* smem_p_fp8 = reinterpret_cast<uint8_t*>(smem_raw + 175104);
    const int smem_p_fp8_addr = smem + 175104;
    uint8_t* smem_row0 = reinterpret_cast<uint8_t*>(smem_raw + 192512);
    const int smem_row0_addr = smem + 192512;
    unsigned int* work_response = reinterpret_cast<unsigned int*>(smem_raw + 191488);
    const int work_response_addr = smem + 191488;

    // Mbarrier init (26 pipeline groups, 0 ordered-sequence groups, 53 barriers)
    // Mbarriers at smem_raw[0..424)

    if (warp == 0) {
        // q_full: 1 barriers, init_count=1
        // q_empty: 1 barriers, init_count=1
        // --- pipeline 'k_pipe' ---
        // k_full: 2 barriers, init_count=1
        // k_empty: 2 barriers, init_count=2
        // --- pipeline 'index_pipe' ---
        // index_full: 6 barriers, init_count=32
        // index_empty: 6 barriers, init_count=256
        // s_full: 2 barriers, init_count=1
        // p_full: 2 barriers, init_count=128
        // split_pv_p_empty: 2 barriers, init_count=1
        // s_empty: 2 barriers, init_count=128
        // stats: 2 barriers, init_count=128
        // sum_ready: 1 barriers, init_count=128
        // source_sum_empty: 1 barriers, init_count=128
        // o_empty: 2 barriers, init_count=128
        // o_full: 2 barriers, init_count=1
        // s_seeded: 1 barriers, init_count=256
        // q_pair_ready: 1 barriers, init_count=64
        // kv_pair_ready: 1 barriers, init_count=64
        // pv_pair_ready: 2 barriers, init_count=64
        // tmem_dealloc: 1 barriers, init_count=448
        // tmem_dealloc_peer: 1 barriers, init_count=32
        // --- pipeline 'source_work_pipe' ---
        // source_work_full: 2 barriers, init_count=1
        // source_work_empty: 2 barriers, init_count=480
        // --- pipeline 'source_throttle_pipe' ---
        // source_throttle_full: 2 barriers, init_count=128
        // source_throttle_empty: 2 barriers, init_count=32
        // row0_full: 4 barriers, init_count=1
        // Warp-cooperative initialization in physical record order.
        uint32_t _mbarrier_init_count_0_0 = 128;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(24), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(22), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(20), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(18), "r"((uint32_t)(256)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(12), "r"((uint32_t)(32)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(6), "r"((uint32_t)(2)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_0) : "r"(lane), "n"(4), "r"((uint32_t)(1)));
        mbarrier_init(smem + 0 + lane * 8, _mbarrier_init_count_0_0);
        uint32_t _mbarrier_init_count_0_32 = 1;
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(17), "r"((uint32_t)(32)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(15), "r"((uint32_t)(128)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(13), "r"((uint32_t)(480)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(11), "r"((uint32_t)(1)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(9), "r"((uint32_t)(32)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(8), "r"((uint32_t)(448)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(7), "r"((uint32_t)(64)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(3), "r"((uint32_t)(256)));
        asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, %3, %0, p; }" : "+r"(_mbarrier_init_count_0_32) : "r"(lane), "n"(2), "r"((uint32_t)(1)));
        if (lane < 21) {
            mbarrier_init(smem + 256 + lane * 8, _mbarrier_init_count_0_32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 424);
    if (warp == 8) {
        int _tmem_hold = smem + 424;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const int taddr = tmem_addr_storage[0];

    // Kernel post-init ops
    const int tmem_tmem_scratch = taddr;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 136;");
    }

    // ---- Role: index_warp ----
    if (warp == 9) {
        { // index_warp_main
            const int index_dummy = 0;
            int all_num_kv_tiles = (sparse_topk + 128 - 1) / 128;
            unsigned int index_prod_stage = 0;
            unsigned int source_work_stage = 0;
            unsigned int source_work_x = blockIdx.x;
            unsigned int source_work_z = blockIdx.z;
            unsigned int _phase_index_empty = 1;
            unsigned int _phase_source_work_full = 0;
            #pragma unroll 1
            for (unsigned int static_work = 0; static_work < 514; static_work++) {
                int split_idx = 0;
                int query_idx = source_work_x;
                int source_work_valid = source_work_z * (unsigned int)max_q_len + source_work_x < (unsigned int)num_query_tokens;
                int mapped_query_idx = source_work_z * (unsigned int)max_q_len + source_work_x;
                if (source_work_valid != 0) {
                    int index_lens = sparse_topk_lens[mapped_query_idx];
                    #pragma unroll 1
                    for (int index_pass = 0; index_pass < 1; index_pass++) {
                        mbarrier_wait(index_empty_addr + (index_prod_stage) * 8, _phase_index_empty);
                        int index_stage_base = smem_sparse_indices_addr + index_prod_stage * 1024;
                        int stage_row_base = index_pass * 256;
                        #pragma unroll
                        for (int index_half = 0; index_half < 2; index_half++) {
                            int index_offset = index_half * 128 + lane * 4;
                            int tile_col_base = stage_row_base + index_half * 128;
                            int* row_tile_ptr = ((tile_col_base < 128) ? (swa_indices + (mapped_query_idx * swa_index_stride)) : (compressed_indices + (mapped_query_idx * compressed_index_stride + (tile_col_base - 128))));
                            int lane_col = tile_col_base + lane * 4;
                            int row_stride = ((tile_col_base < 128) ? swa_index_stride : compressed_index_stride);
                            int row_vec_misaligned = mapped_query_idx * row_stride & 3;
                            if (lane_col + 4 <= sparse_topk && row_vec_misaligned == 0) {
                                asm volatile("cp.async.cg.shared::cta.global.L2::128B [%0], [%1], 16;"
                                    :: "r"(index_stage_base + index_offset * 4), "l"(row_tile_ptr + (lane * 4)));
                            } else {
                                int tail_rows[4];
                                int tail_fill = -1;
                                if (tile_col_base < sparse_topk) {
                                    tail_fill = row_tile_ptr[0];
                                }
                                #pragma unroll
                                for (int row_i = 0; row_i < 4; row_i++) {
                                    tail_rows[row_i] = tail_fill;
                                }
                                #pragma unroll
                                for (int row_i_1 = 0; row_i_1 < 4; row_i_1++) {
                                    if (lane_col + row_i_1 < sparse_topk) {
                                        tail_rows[row_i_1] = row_tile_ptr[lane * 4 + row_i_1];
                                    }
                                }
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(index_stage_base + index_offset * 4), "r"(tail_rows[0]), "r"(tail_rows[1]), "r"(tail_rows[2]), "r"(tail_rows[3]) : "memory");
                                asm volatile("fence.release.cta;" ::: "memory");
                            }
                        }
                        asm volatile(
                            "{\n\t"
                            "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                            "}"
                            :: "r"(index_full_addr + (index_prod_stage) * 8) : "memory");
                        index_prod_stage += 1;
                        if (index_prod_stage == 6) { index_prod_stage = 0; _phase_index_empty ^= 1; }
                    }
                    int _max_0 = ((index_lens + sparse_topk_lens_offset) > (0) ? (index_lens + sparse_topk_lens_offset) : (0));
                    int active_topk = ((_max_0) < (sparse_topk) ? (_max_0) : (sparse_topk));
                    int _max_1 = ((active_topk) > (1) ? (active_topk) : (1));
                    all_num_kv_tiles = (_max_1 + 128 - 1) / 128;
                    int tiles_per_split = all_num_kv_tiles + 1 - 1;
                    int first_tile = split_idx * tiles_per_split;
                    int num_index_passes = (tiles_per_split + 1) / 2;
                    #pragma unroll 1
                    for (int index_pass_1 = 1; index_pass_1 < num_index_passes; index_pass_1++) {
                        mbarrier_wait(index_empty_addr + (index_prod_stage) * 8, _phase_index_empty);
                        int index_stage_base_1 = smem_sparse_indices_addr + index_prod_stage * 1024;
                        int stage_row_base_1 = index_pass_1 * 256;
                        #pragma unroll
                        for (int index_half_1 = 0; index_half_1 < 2; index_half_1++) {
                            int index_offset_1 = index_half_1 * 128 + lane * 4;
                            int tile_col_base_1 = first_tile * 128 + stage_row_base_1 + index_half_1 * 128;
                            int* row_tile_ptr_1 = ((tile_col_base_1 < 128) ? (swa_indices + (mapped_query_idx * swa_index_stride)) : (compressed_indices + (mapped_query_idx * compressed_index_stride + (tile_col_base_1 - 128))));
                            int lane_col_1 = tile_col_base_1 + lane * 4;
                            int row_stride_1 = ((tile_col_base_1 < 128) ? swa_index_stride : compressed_index_stride);
                            int row_vec_misaligned_1 = mapped_query_idx * row_stride_1 & 3;
                            if (lane_col_1 + 4 <= sparse_topk && row_vec_misaligned_1 == 0) {
                                asm volatile("cp.async.cg.shared::cta.global.L2::128B [%0], [%1], 16;"
                                    :: "r"(index_stage_base_1 + index_offset_1 * 4), "l"(row_tile_ptr_1 + (lane * 4)));
                            } else {
                                int tail_rows_1[4];
                                int tail_fill_1 = -1;
                                if (tile_col_base_1 < sparse_topk) {
                                    tail_fill_1 = row_tile_ptr_1[0];
                                }
                                #pragma unroll
                                for (int row_i_2 = 0; row_i_2 < 4; row_i_2++) {
                                    tail_rows_1[row_i_2] = tail_fill_1;
                                }
                                #pragma unroll
                                for (int row_i_3 = 0; row_i_3 < 4; row_i_3++) {
                                    if (lane_col_1 + row_i_3 < sparse_topk) {
                                        tail_rows_1[row_i_3] = row_tile_ptr_1[lane * 4 + row_i_3];
                                    }
                                }
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(index_stage_base_1 + index_offset_1 * 4), "r"(tail_rows_1[0]), "r"(tail_rows_1[1]), "r"(tail_rows_1[2]), "r"(tail_rows_1[3]) : "memory");
                                asm volatile("fence.release.cta;" ::: "memory");
                            }
                        }
                        asm volatile(
                            "{\n\t"
                            "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n\t"
                            "}"
                            :: "r"(index_full_addr + (index_prod_stage) * 8) : "memory");
                        index_prod_stage += 1;
                        if (index_prod_stage == 6) { index_prod_stage = 0; _phase_index_empty ^= 1; }
                    }
                }
                mbarrier_wait(source_work_full_addr + (source_work_stage) * 8, _phase_source_work_full);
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
                    : "r"(work_response_addr + source_work_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid)
                    : "r"(work_response_addr + source_work_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_1)
                    : "r"(work_response_addr + source_work_stage * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_2 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_2)
                    : "r"(work_response_addr + source_work_stage * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(source_work_empty_addr + (source_work_stage) * 8), "r"(0) : "memory");
                source_work_stage += 1;
                if (source_work_stage == 2) { source_work_stage = 0; _phase_source_work_full ^= 1; }
                if (clc_valid == 0) {
                    break;
                }
                source_work_x = clc_ctaid + (unsigned int)cta_rank;
                source_work_z = clc_ctaid_2;
            }
            // Drain this warp's last index copies before the issuing lanes exit.
            asm volatile("cp.async.wait_all;" ::: "memory");
        }
    }
    // ---- Role: load_warp ----
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
        { // load_warp_main
            const int wg2_dummy = 0;
            const int load_warp_rank = warp - 12;
            int all_num_kv_tiles_1 = (sparse_topk + 128 - 1) / 128;
            unsigned int load_k_stage = 0;
            unsigned int load_v_stage = 0;
            unsigned int load_kv_stage = 0;
            unsigned int load_k_index_stage = 0;
            unsigned int load_v_index_stage = 0;
            int k_cta_offset = 0;
            unsigned int source_work_stage_1 = 0;
            unsigned int source_throttle_stage = 0;
            unsigned int source_work_x_1 = blockIdx.x;
            unsigned int source_work_z_1 = blockIdx.z;
            int row0_staged = 0;
            unsigned int _phase_source_throttle_empty = 1;
            unsigned int _phase_index_full = 0;
            unsigned int _phase_k_empty = 1;
            unsigned int _phase_source_work_full_1 = 0;
            #pragma unroll 1
            for (unsigned int work_idx = 0; work_idx < 514; work_idx++) {
                int split_idx_1 = 0;
                int query_idx_1 = source_work_x_1 >> 1;
                int v_chunk = source_work_x_1 & 1;
                split_idx_1 = 0;
                query_idx_1 = source_work_x_1;
                v_chunk = 0;
                {
                    mbarrier_wait(source_throttle_empty_addr + (source_throttle_stage) * 8, _phase_source_throttle_empty);
                    mbarrier_arrive(source_throttle_full_addr + (source_throttle_stage) * 8);
                    source_throttle_stage += 1;
                    if (source_throttle_stage == 2) { source_throttle_stage = 0; _phase_source_throttle_empty ^= 1; }
                }
                int source_work_valid_1 = source_work_z_1 * (unsigned int)max_q_len + source_work_x_1 < (unsigned int)num_query_tokens;
                int mapped_query_idx_1 = source_work_z_1 * (unsigned int)max_q_len + source_work_x_1;
                if (source_work_valid_1 != 0) {
                    int _max_0_1 = ((sparse_topk_lens[mapped_query_idx_1] + sparse_topk_lens_offset) > (0) ? (sparse_topk_lens[mapped_query_idx_1] + sparse_topk_lens_offset) : (0));
                    int active_topk_1 = ((_max_0_1) < (sparse_topk) ? (_max_0_1) : (sparse_topk));
                    int _max_1_1 = ((active_topk_1) > (1) ? (active_topk_1) : (1));
                    all_num_kv_tiles_1 = (_max_1_1 + 128 - 1) / 128;
                    int tiles_per_split_1 = all_num_kv_tiles_1 + 1 - 1;
                    int first_tile_1 = split_idx_1 * tiles_per_split_1;
                    int num_kv_tiles = tiles_per_split_1;
                    int sparse_extent = num_kv_tiles * 128;
                    if (load_warp_rank < 4) {
                        #pragma unroll 1
                        for (int tile = 0; tile < num_kv_tiles; tile++) {
                            if ((tile & 1) == 0) {
                                mbarrier_wait(index_full_addr + (load_k_index_stage) * 8, _phase_index_full);
                            }
                            int bk_group = lane;
                            int bk_feature_chunk = load_warp_rank;
                            int bk_group_offset = (tile & 1) * 128 + k_cta_offset + bk_group * 4;
                            int bk_raw_rows[4];
                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                : "=r"(*reinterpret_cast<uint32_t*>(&bk_raw_rows[0])), "=r"(*reinterpret_cast<uint32_t*>(&bk_raw_rows[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&bk_raw_rows[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&bk_raw_rows[(0) + 3]))
                                : "r"(smem_sparse_indices_addr + load_k_index_stage * 1024 + (unsigned int)(bk_group_offset * 4)));
                            mbarrier_wait(k_empty_addr + (load_k_stage) * 8, _phase_k_empty);
                            if (load_warp_rank == 0) {
                                if (elect_sync()) {
                                    mbarrier_arrive_expect_tx(k_full_addr + (load_k_stage) * 8, 65536);
                                }
                            }
                            int bk_dst = smem_k_full_addr + load_k_stage * 65536 + (unsigned int)(bk_feature_chunk * 16384);
                            if (first_tile_1 + tile == 0) {
                                if (all_num_kv_tiles_1 == 1) {
                                    int bk_next0 = __shfl_down_sync(0xFFFFFFFF, bk_raw_rows[0], 1, 32);
                                    int bk_local_ok = bk_raw_rows[0] >= 0 && bk_raw_rows[1] == bk_raw_rows[0] + 1 && bk_raw_rows[2] == bk_raw_rows[0] + 2 && bk_raw_rows[3] == bk_raw_rows[0] + 3;
                                    int bk_link_ok = (lane & 3) == 3 || bk_next0 == bk_raw_rows[3] + 1;
                                    unsigned int _warp_vote_2 = __ballot_sync(0xFFFFFFFF, (bk_local_ok & bk_link_ok) != 0);
                                    int bk_ballot = _warp_vote_2;
                                    int bk_my_chunk = bk_ballot >> (lane >> 2 << 2) & 15;
                                    #pragma unroll
                                    for (int bk_chunk = 0; bk_chunk < 8; bk_chunk++) {
                                        int bk_first = __shfl_sync(0xFFFFFFFF, bk_raw_rows[0], bk_chunk * 4);
                                        int bk_chunk_ok = bk_ballot >> bk_chunk * 4 & 15;
                                        if (bk_chunk_ok == 15) {
                                            if (elect_sync()) {
                                                tma_2d_gmem2smem(bk_dst + bk_chunk * 2048, (&tmap_swa_k), bk_feature_chunk * 128, bk_first, k_full_addr + (load_k_stage) * 8);
                                            }
                                        }
                                    }
                                    int row0_group = (bk_raw_rows[0] & bk_raw_rows[1] & bk_raw_rows[2] & bk_raw_rows[3]) < 0;
                                    if (bk_my_chunk != 15) {
                                        if (row0_group == 0) {
                                            tma_gather4_gmem2smem(bk_dst + bk_group * 512, (&tmap_swa_kv), bk_feature_chunk * 128, ((bk_raw_rows[0] >= 0) ? bk_raw_rows[0] : 0), ((bk_raw_rows[1] >= 0) ? bk_raw_rows[1] : 0), ((bk_raw_rows[2] >= 0) ? bk_raw_rows[2] : 0), ((bk_raw_rows[3] >= 0) ? bk_raw_rows[3] : 0), k_full_addr + (load_k_stage) * 8);
                                        }
                                    }
                                    int _warp_vote_3 = __any_sync(0xFFFFFFFF, row0_group != 0);
                                    if (_warp_vote_3 != 0) {
                                        int warp_id_in_role = warp - 12;
                                        int row0_src = smem_row0_addr + (unsigned int)(warp_id_in_role * 1024);
                                        if (row0_staged == 0) {
                                            if (elect_sync()) {
                                                mbarrier_arrive_expect_tx(row0_full_addr + (warp_id_in_role) * 8, 512);
                                                tma_gather4_gmem2smem(row0_src, (&tmap_swa_kv), bk_feature_chunk * 128, 0, 0, 0, 0, row0_full_addr + (warp_id_in_role) * 8);
                                            }
                                            mbarrier_wait(row0_full_addr + (warp_id_in_role) * 8, 0);
                                            int row0_phase = 4 + (lane >> 3);
                                            int row0_chunk = lane & 7;
                                            int row0_from = row0_src + (row0_phase - 4) * 128 + ((row0_chunk ^ row0_phase - 4) << 4);
                                            int row0_to = row0_src + row0_phase * 128 + ((row0_chunk ^ row0_phase) << 4);
                                            int row0_copy[4];
                                            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                                                : "=r"(*reinterpret_cast<uint32_t*>(&row0_copy[0])), "=r"(*reinterpret_cast<uint32_t*>(&row0_copy[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&row0_copy[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&row0_copy[(0) + 3]))
                                                : "r"(row0_from) : "memory");
                                            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(row0_to), "r"(row0_copy[0]), "r"(row0_copy[1]), "r"(row0_copy[2]), "r"(row0_copy[3]) : "memory");
                                            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                                            __syncwarp();
                                            row0_staged = 1;
                                        }
                                        if (row0_group != 0) {
                                            uint32_t _mbar_peer_4;
                                            asm(
                                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                                : "=r"(_mbar_peer_4) : "r"(k_full_addr + (load_k_stage) * 8), "r"(0));
                                            uint32_t _cluster_mapa_5;
                                            asm volatile(
                                                "mapa.shared::cluster.u32 %0, %1, %2;"
                                                : "=r"(_cluster_mapa_5) : "r"((unsigned int)(bk_dst + bk_group * 512)), "r"(0));
                                            asm volatile(
                                                "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes"
                                                " [%0], [%1], %2, [%3];"
                                                :: "r"(_cluster_mapa_5), "r"(row0_src + (bk_group & 1) * 512), "r"((uint32_t)(512)), "r"(_mbar_peer_4)
                                                : "memory");
                                        }
                                    }
                                } else {
                                    tma_gather4_gmem2smem(bk_dst + bk_group * 512, (&tmap_swa_kv), bk_feature_chunk * 128, ((bk_raw_rows[0] >= 0) ? bk_raw_rows[0] : 0), ((bk_raw_rows[1] >= 0) ? bk_raw_rows[1] : 0), ((bk_raw_rows[2] >= 0) ? bk_raw_rows[2] : 0), ((bk_raw_rows[3] >= 0) ? bk_raw_rows[3] : 0), k_full_addr + (load_k_stage) * 8);
                                }
                            } else {
                                tma_gather4_gmem2smem(bk_dst + bk_group * 512, (&tmap_compressed_kv), bk_feature_chunk * 128, ((bk_raw_rows[0] >= 0) ? bk_raw_rows[0] : 0), ((bk_raw_rows[1] >= 0) ? bk_raw_rows[1] : 0), ((bk_raw_rows[2] >= 0) ? bk_raw_rows[2] : 0), ((bk_raw_rows[3] >= 0) ? bk_raw_rows[3] : 0), k_full_addr + (load_k_stage) * 8);
                            }
                            load_k_stage += 1;
                            if (load_k_stage == 2) { load_k_stage = 0; _phase_k_empty ^= 1; }
                            if ((tile & 1) != 0 || tile + 1 == num_kv_tiles) {
                                mbarrier_arrive(index_empty_addr + (load_k_index_stage) * 8);
                                load_k_index_stage += 1;
                                if (load_k_index_stage == 6) { load_k_index_stage = 0; _phase_index_full ^= 1; }
                            }
                        }
                    }
                }
                mbarrier_wait(source_work_full_addr + (source_work_stage_1) * 8, _phase_source_work_full_1);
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
                    : "r"(work_response_addr + source_work_stage_1 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_3)
                    : "r"(work_response_addr + source_work_stage_1 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_1_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_1_1)
                    : "r"(work_response_addr + source_work_stage_1 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_2_1 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_2_1)
                    : "r"(work_response_addr + source_work_stage_1 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(source_work_empty_addr + (source_work_stage_1) * 8), "r"(0) : "memory");
                source_work_stage_1 += 1;
                if (source_work_stage_1 == 2) { source_work_stage_1 = 0; _phase_source_work_full_1 ^= 1; }
                if (clc_valid_1 == 0) {
                    break;
                }
                source_work_x_1 = clc_ctaid_3 + (unsigned int)cta_rank;
                source_work_z_1 = clc_ctaid_2_1;
            }
            mbarrier_arrive(tmem_dealloc_addr);
        }
    }
    // ---- Role: softmax_wg ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 152;");
        { // softmax_wg_main
            float softmax_scale_log2 = bmm1_scale[0] * 1.442695f;
            const int wg_dummy_inc = 0;
            int all_num_kv_tiles_2 = (sparse_topk + 128 - 1) / 128;
            const int tmem_row_base = warp % 4 * 16;
            const int tmem_score_row_base = (int)(warp % 4 * 32);
            const int n_half = (int)(lane / 16);
            const int my_row = tmem_row_base + lane % 16;
            const int stats_row = n_half * 64 + my_row;
            int softmax_tile_cursor = 0;
            unsigned int softmax_index_stage = 0;
            unsigned int source_work_stage_2 = 0;
            unsigned int source_work_x_2 = blockIdx.x;
            unsigned int source_work_z_2 = blockIdx.z;
            int swa_cum_begin = 0;
            int swa_entry0 = 0;
            int swa_entry1 = 0;
            int lane_request = lane;
            int lane_load = ((lane_request) < (batch_size - 1) ? (lane_request) : (batch_size - 1));
            int swa_seq_len0 = seq_lens[lane_load];
            int lane_request_0 = 32 + lane;
            int lane_load_3 = ((lane_request_0) < (batch_size - 1) ? (lane_request_0) : (batch_size - 1));
            int swa_seq_len1 = seq_lens[lane_load_3];
            if (ragged_query != 0) {
                swa_cum_begin = cum_seq_lens_q[0];
                int lane_entry = lane + 1;
                int lane_load_4 = ((lane_entry) < (batch_size) ? (lane_entry) : (batch_size));
                swa_entry0 = cum_seq_lens_q[lane_load_4];
                int lane_entry_0 = 32 + lane + 1;
                int lane_load_5 = ((lane_entry_0) < (batch_size) ? (lane_entry_0) : (batch_size));
                swa_entry1 = cum_seq_lens_q[lane_load_5];
            }
            unsigned int _phase_index_full_1 = 0;
            unsigned int _phase_source_sum_empty_0 = 1;
            unsigned int _phase_source_work_full_2 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_1 = 0; work_idx_1 < 514; work_idx_1++) {
                int split_idx_2 = 0;
                int query_idx_2 = source_work_x_2 >> 1;
                split_idx_2 = 0;
                query_idx_2 = source_work_x_2;
                int source_work_valid_2 = source_work_z_2 * (unsigned int)max_q_len + source_work_x_2 < (unsigned int)num_query_tokens;
                int mapped_query_idx_2 = source_work_z_2 * (unsigned int)max_q_len + source_work_x_2;
                if (source_work_valid_2 != 0) {
                    int _max_0_2 = ((sparse_topk_lens[mapped_query_idx_2] + sparse_topk_lens_offset) > (0) ? (sparse_topk_lens[mapped_query_idx_2] + sparse_topk_lens_offset) : (0));
                    int active_topk_2 = ((_max_0_2) < (sparse_topk) ? (_max_0_2) : (sparse_topk));
                    int _max_1_2 = ((active_topk_2) > (1) ? (active_topk_2) : (1));
                    all_num_kv_tiles_2 = (_max_1_2 + 128 - 1) / 128;
                    int tiles_per_split_2 = all_num_kv_tiles_2 + 1 - 1;
                    int first_tile_2 = split_idx_2 * tiles_per_split_2;
                    int num_kv_tiles_1 = tiles_per_split_2;
                    int query_batch = mapped_query_idx_2 / max_q_len;
                    int query_offset = mapped_query_idx_2 - query_batch * max_q_len;
                    int query_length = max_q_len;
                    int seq_len = 0;
                    if (ragged_query != 0) {
                        query_batch = 0;
                        if (batch_size > 64) {
                            #pragma unroll 2
                            for (int chunk = 0; chunk < (batch_size + 31) / 32; chunk++) {
                                int lane_entry_1 = chunk * 32 + lane + 1;
                                int lane_load_0 = ((lane_entry_1) < (batch_size) ? (lane_entry_1) : (batch_size));
                                unsigned int started = __ballot_sync(0xFFFFFFFF, lane_entry_1 <= batch_size && mapped_query_idx_2 >= cum_seq_lens_q[lane_load_0]);
                                query_batch = query_batch + (int)(unsigned int)__popc(started);
                            }
                            int scan_begin = cum_seq_lens_q[query_batch];
                            query_length = cum_seq_lens_q[query_batch + 1] - scan_begin;
                            query_offset = mapped_query_idx_2 - scan_begin;
                            seq_len = seq_lens[query_batch];
                        } else {
                            int lane_entry0 = lane + 1;
                            int lane_entry1 = lane + 33;
                            unsigned int started0 = __ballot_sync(0xFFFFFFFF, lane_entry0 <= batch_size && mapped_query_idx_2 >= swa_entry0);
                            unsigned int started1 = __ballot_sync(0xFFFFFFFF, lane_entry1 <= batch_size && mapped_query_idx_2 >= swa_entry1);
                            query_batch = (int)(unsigned int)__popc(started0) + (int)(unsigned int)__popc(started1);
                            int prev_lane = query_batch - 1 & 31;
                            int cur_lane = query_batch & 31;
                            int begin0 = __shfl_sync(0xFFFFFFFF, swa_entry0, prev_lane);
                            int begin1 = __shfl_sync(0xFFFFFFFF, swa_entry1, prev_lane);
                            int end0 = __shfl_sync(0xFFFFFFFF, swa_entry0, cur_lane);
                            int end1 = __shfl_sync(0xFFFFFFFF, swa_entry1, cur_lane);
                            int len0 = __shfl_sync(0xFFFFFFFF, swa_seq_len0, cur_lane);
                            int len1 = __shfl_sync(0xFFFFFFFF, swa_seq_len1, cur_lane);
                            int staged_begin = swa_cum_begin;
                            if (query_batch > 0) {
                                staged_begin = begin0;
                            }
                            if (query_batch > 32) {
                                staged_begin = begin1;
                            }
                            int staged_end = end0;
                            seq_len = len0;
                            if (query_batch >= 32) {
                                staged_end = end1;
                                seq_len = len1;
                            }
                            query_length = staged_end - staged_begin;
                            query_offset = mapped_query_idx_2 - staged_begin;
                        }
                    } else {
                        seq_len = seq_lens[query_batch];
                    }
                    int visible = seq_len - query_length + query_offset + 1;
                    if (visible < 0) {
                        visible = 0;
                    }
                    if (visible > 128) {
                        visible = 128;
                    }
                    int swa_visible = visible;
                    int swa_tile_cols = active_topk_2;
                    if (swa_tile_cols > swa_visible) {
                        swa_tile_cols = swa_visible;
                    }
                    float row_max_val = -CUDART_INF_F;
                    float row_sum_val = 0.0f;
                    int sink_head = my_row;
                    #pragma unroll 1
                    for (int tile_1 = 0; tile_1 < num_kv_tiles_1; tile_1++) {
                        int pipeline_tile = softmax_tile_cursor + tile_1;
                        int phase = pipeline_tile & 1;
                        int s_off = ((phase != 0) ? 128 : 0);
                        int s_base = taddr + (unsigned int)s_off + (unsigned int)(tmem_score_row_base << 16);
                        float new_max = row_max_val;
                        int valid_sparse_cols = ((first_tile_2 + tile_1 == 0) ? swa_tile_cols : active_topk_2);
                        valid_sparse_cols = valid_sparse_cols - (first_tile_2 + tile_1) * 128 - n_half * 64;
                        if (valid_sparse_cols < 0) {
                            valid_sparse_cols = 0;
                        }
                        if (valid_sparse_cols > 64) {
                            valid_sparse_cols = 64;
                        }
                        mbarrier_wait(index_full_addr + (softmax_index_stage) * 8, _phase_index_full_1);
                        int index_tile_addr = smem_sparse_indices_addr + softmax_index_stage * 1024 + (unsigned int)((tile_1 & 1) * 512);
                        int index_lane_addr = index_tile_addr + (n_half * 64 + lane) * 4;
                        int staged_index[2];
                        unsigned int invalid_cols[2];
                        unsigned int any_invalid = 0;
                        unsigned int m64_any_invalid_tile = 0;
                        int staged_index_all[4];
                        unsigned int invalid_all[4];
                        #pragma unroll
                        for (int w = 0; w < 4; w++) {
                            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(*reinterpret_cast<uint32_t*>(&staged_index_all[w])) : "r"(index_tile_addr + (w * 32 + lane) * 4));
                            unsigned int _warp_vote_2_1 = __ballot_sync(0xFFFFFFFF, staged_index_all[w] < 0);
                            invalid_all[w] = _warp_vote_2_1;
                        }
                        invalid_cols[0] = ((n_half == 0) ? invalid_all[0] : invalid_all[2]);
                        invalid_cols[1] = ((n_half == 0) ? invalid_all[1] : invalid_all[3]);
                        any_invalid = invalid_cols[0] | invalid_cols[1];
                        m64_any_invalid_tile = invalid_all[0] | invalid_all[1] | (invalid_all[2] | invalid_all[3]);
                        if ((tile_1 & 1) != 0 || tile_1 + 1 == num_kv_tiles_1) {
                            mbarrier_arrive(index_empty_addr + (softmax_index_stage) * 8);
                            softmax_index_stage += 1;
                            if (softmax_index_stage == 6) { softmax_index_stage = 0; _phase_index_full_1 ^= 1; }
                        }
                        int _stage_s_full = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                        int _parity_s_full = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2);
                        uint32_t _mbar_token_4 = mbarrier_try_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                        int _stage_s_full_1 = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                        int _parity_s_full_1 = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2);
                        mbarrier_wait_token(s_full_addr + (_stage_s_full_1) * 8, _parity_s_full_1, _mbar_token_4);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float _tmem_load_0[4];
                        tmem_ld_x4(&_tmem_load_0[0], s_base);
                        float score_tile_max = -CUDART_INF_F;
                        float score_tile_max_hi = -CUDART_INF_F;
                        float sv_split[64];
                        int m64_tile_valid_cols = ((first_tile_2 + tile_1 == 0) ? swa_tile_cols : active_topk_2) - (first_tile_2 + tile_1) * 128;
                        if (m64_tile_valid_cols < 0) {
                            m64_tile_valid_cols = 0;
                        }
                        if (m64_tile_valid_cols > 128) {
                            m64_tile_valid_cols = 128;
                        }
                        if (m64_tile_valid_cols == 128 && m64_any_invalid_tile == 0) {
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x32bx2.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32], 64;"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sv_split[0])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[1])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[2])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[3])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[4])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[5])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[6])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[7])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[8])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[9])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[10])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[11])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[12])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[13])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[14])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[15])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[16])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[17])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[18])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[19])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[20])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[21])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[22])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[23])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[24])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[25])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[26])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[27])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[28])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[29])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[30])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[31]))
                                : "r"(s_base));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x32bx2.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32], 64;"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sv_split[32])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[33])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[34])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[35])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[36])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[37])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[38])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[39])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[40])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[41])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[42])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[43])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[44])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[45])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[46])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[47])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[48])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[49])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[50])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[51])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[52])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[53])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[54])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[55])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[56])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[57])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[58])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[59])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[60])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[61])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[62])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[63]))
                                : "r"(s_base + 32));
                            float _max3_6;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_6) : "f"(sv_split[0]), "f"(sv_split[1]), "f"(sv_split[2]));
                            float _max3_7;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_7) : "f"(sv_split[3]), "f"(sv_split[4]), "f"(sv_split[5]));
                            float _max3_8;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_8) : "f"(sv_split[6]), "f"(sv_split[7]), "f"(sv_split[8]));
                            float _max3_5;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_5) : "f"(_max3_6), "f"(_max3_7), "f"(_max3_8));
                            float _max3_10;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_10) : "f"(sv_split[9]), "f"(sv_split[10]), "f"(sv_split[11]));
                            float _max3_11;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_11) : "f"(sv_split[12]), "f"(sv_split[13]), "f"(sv_split[14]));
                            float _max3_12;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_12) : "f"(sv_split[15]), "f"(sv_split[16]), "f"(sv_split[17]));
                            float _max3_9;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_9) : "f"(_max3_10), "f"(_max3_11), "f"(_max3_12));
                            float _max3_14;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_14) : "f"(sv_split[18]), "f"(sv_split[19]), "f"(sv_split[20]));
                            float _max3_15;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_15) : "f"(sv_split[21]), "f"(sv_split[22]), "f"(sv_split[23]));
                            float _max3_16;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_16) : "f"(sv_split[24]), "f"(sv_split[25]), "f"(sv_split[26]));
                            float _max3_13;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_13) : "f"(_max3_14), "f"(_max3_15), "f"(_max3_16));
                            float _max3_4;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_4) : "f"(_max3_5), "f"(_max3_9), "f"(_max3_13));
                            float _max3_19;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_19) : "f"(sv_split[27]), "f"(sv_split[28]), "f"(sv_split[29]));
                            float _max3_20;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_20) : "f"(sv_split[30]), "f"(sv_split[31]), "f"(sv_split[32]));
                            float _max3_21;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_21) : "f"(sv_split[33]), "f"(sv_split[34]), "f"(sv_split[35]));
                            float _max3_18;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_18) : "f"(_max3_19), "f"(_max3_20), "f"(_max3_21));
                            float _max3_23;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_23) : "f"(sv_split[36]), "f"(sv_split[37]), "f"(sv_split[38]));
                            float _max3_24;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_24) : "f"(sv_split[39]), "f"(sv_split[40]), "f"(sv_split[41]));
                            float _max3_25;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_25) : "f"(sv_split[42]), "f"(sv_split[43]), "f"(sv_split[44]));
                            float _max3_22;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_22) : "f"(_max3_23), "f"(_max3_24), "f"(_max3_25));
                            float _max3_27;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_27) : "f"(sv_split[45]), "f"(sv_split[46]), "f"(sv_split[47]));
                            float _max3_28;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_28) : "f"(sv_split[48]), "f"(sv_split[49]), "f"(sv_split[50]));
                            float _max3_29;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_29) : "f"(sv_split[51]), "f"(sv_split[52]), "f"(sv_split[53]));
                            float _max3_26;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_26) : "f"(_max3_27), "f"(_max3_28), "f"(_max3_29));
                            float _max3_17;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_17) : "f"(_max3_18), "f"(_max3_22), "f"(_max3_26));
                            float _max3_31;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_31) : "f"(sv_split[54]), "f"(sv_split[55]), "f"(sv_split[56]));
                            float _max3_32;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_32) : "f"(sv_split[57]), "f"(sv_split[58]), "f"(sv_split[59]));
                            float _max3_33;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_33) : "f"(sv_split[60]), "f"(sv_split[61]), "f"(sv_split[62]));
                            float _max3_30;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_30) : "f"(_max3_31), "f"(_max3_32), "f"(_max3_33));
                            float _max3_3;
                            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
                            #error "Max3 requires PTX three-input max.f32 support on sm_100+"
                            #endif
                            asm volatile("max.f32 %0, %1, %2, %3;" : "=f"(_max3_3) : "f"(_max3_4), "f"(_max3_17), "f"(max_noftz(_max3_30, sv_split[63])));
                            score_tile_max = _max3_3;
                        } else {
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x32bx2.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32], 64;"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sv_split[0])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[1])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[2])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[3])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[4])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[5])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[6])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[7])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[8])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[9])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[10])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[11])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[12])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[13])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[14])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[15])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[16])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[17])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[18])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[19])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[20])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[21])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[22])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[23])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[24])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[25])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[26])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[27])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[28])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[29])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[30])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[31]))
                                : "r"(s_base));
                            asm volatile(
                                "tcgen05.ld.sync.aligned.16x32bx2.x32.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32], 64;"
                                : "=r"(*reinterpret_cast<uint32_t*>(&sv_split[32])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[33])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[34])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[35])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[36])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[37])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[38])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[39])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[40])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[41])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[42])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[43])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[44])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[45])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[46])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[47])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[48])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[49])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[50])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[51])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[52])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[53])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[54])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[55])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[56])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[57])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[58])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[59])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[60])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[61])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[62])), "=r"(*reinterpret_cast<uint32_t*>(&sv_split[63]))
                                : "r"(s_base + 32));
                            uint32_t _thresh_mask_34;
                            {
                                int _lim_35 = valid_sparse_cols;
                                if (_lim_35 <= 0) { _thresh_mask_34 = 0u; }
                                else if (_lim_35 >= 32) { _thresh_mask_34 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_34) : "r"(_lim_35));
                                }
                            }
                            if (!(_thresh_mask_34 & (1u << 0))) sv_split[0] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 1))) sv_split[1] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 2))) sv_split[2] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 3))) sv_split[3] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 4))) sv_split[4] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 5))) sv_split[5] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 6))) sv_split[6] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 7))) sv_split[7] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 8))) sv_split[8] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 9))) sv_split[9] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 10))) sv_split[10] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 11))) sv_split[11] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 12))) sv_split[12] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 13))) sv_split[13] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 14))) sv_split[14] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 15))) sv_split[15] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 16))) sv_split[16] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 17))) sv_split[17] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 18))) sv_split[18] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 19))) sv_split[19] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 20))) sv_split[20] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 21))) sv_split[21] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 22))) sv_split[22] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 23))) sv_split[23] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 24))) sv_split[24] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 25))) sv_split[25] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 26))) sv_split[26] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 27))) sv_split[27] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 28))) sv_split[28] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 29))) sv_split[29] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 30))) sv_split[30] = -CUDART_INF_F;
                            if (!(_thresh_mask_34 & (1u << 31))) sv_split[31] = -CUDART_INF_F;
                            uint32_t _thresh_mask_36;
                            {
                                int _lim_37 = valid_sparse_cols - 32;
                                if (_lim_37 <= 0) { _thresh_mask_36 = 0u; }
                                else if (_lim_37 >= 32) { _thresh_mask_36 = 0xFFFFFFFFu; }
                                else {
                                    asm volatile("{"
                                        ".reg .u32 t;\n\t"
                                        "shl.b32 t, 1, %1;\n\t"
                                        "add.u32 %0, t, -1;\n\t"
                                        "}" : "=r"(_thresh_mask_36) : "r"(_lim_37));
                                }
                            }
                            if (!(_thresh_mask_36 & (1u << 0))) sv_split[32] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 1))) sv_split[33] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 2))) sv_split[34] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 3))) sv_split[35] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 4))) sv_split[36] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 5))) sv_split[37] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 6))) sv_split[38] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 7))) sv_split[39] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 8))) sv_split[40] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 9))) sv_split[41] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 10))) sv_split[42] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 11))) sv_split[43] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 12))) sv_split[44] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 13))) sv_split[45] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 14))) sv_split[46] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 15))) sv_split[47] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 16))) sv_split[48] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 17))) sv_split[49] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 18))) sv_split[50] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 19))) sv_split[51] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 20))) sv_split[52] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 21))) sv_split[53] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 22))) sv_split[54] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 23))) sv_split[55] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 24))) sv_split[56] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 25))) sv_split[57] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 26))) sv_split[58] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 27))) sv_split[59] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 28))) sv_split[60] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 29))) sv_split[61] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 30))) sv_split[62] = -CUDART_INF_F;
                            if (!(_thresh_mask_36 & (1u << 31))) sv_split[63] = -CUDART_INF_F;
                            if (any_invalid != 0) {
                                #pragma unroll
                                for (int w_1 = 0; w_1 < 2; w_1++) {
                                    unsigned int mask_word = invalid_cols[w_1];
                                    sv_split[w_1 * 32] = (((mask_word & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32]);
                                    sv_split[w_1 * 32 + 1] = (((mask_word >> 1 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 1]);
                                    sv_split[w_1 * 32 + 2] = (((mask_word >> 2 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 2]);
                                    sv_split[w_1 * 32 + 3] = (((mask_word >> 3 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 3]);
                                    sv_split[w_1 * 32 + 4] = (((mask_word >> 4 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 4]);
                                    sv_split[w_1 * 32 + 5] = (((mask_word >> 5 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 5]);
                                    sv_split[w_1 * 32 + 6] = (((mask_word >> 6 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 6]);
                                    sv_split[w_1 * 32 + 7] = (((mask_word >> 7 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 7]);
                                    sv_split[w_1 * 32 + 8] = (((mask_word >> 8 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 8]);
                                    sv_split[w_1 * 32 + 9] = (((mask_word >> 9 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 9]);
                                    sv_split[w_1 * 32 + 10] = (((mask_word >> 10 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 10]);
                                    sv_split[w_1 * 32 + 11] = (((mask_word >> 11 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 11]);
                                    sv_split[w_1 * 32 + 12] = (((mask_word >> 12 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 12]);
                                    sv_split[w_1 * 32 + 13] = (((mask_word >> 13 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 13]);
                                    sv_split[w_1 * 32 + 14] = (((mask_word >> 14 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 14]);
                                    sv_split[w_1 * 32 + 15] = (((mask_word >> 15 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 15]);
                                    sv_split[w_1 * 32 + 16] = (((mask_word >> 16 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 16]);
                                    sv_split[w_1 * 32 + 17] = (((mask_word >> 17 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 17]);
                                    sv_split[w_1 * 32 + 18] = (((mask_word >> 18 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 18]);
                                    sv_split[w_1 * 32 + 19] = (((mask_word >> 19 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 19]);
                                    sv_split[w_1 * 32 + 20] = (((mask_word >> 20 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 20]);
                                    sv_split[w_1 * 32 + 21] = (((mask_word >> 21 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 21]);
                                    sv_split[w_1 * 32 + 22] = (((mask_word >> 22 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 22]);
                                    sv_split[w_1 * 32 + 23] = (((mask_word >> 23 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 23]);
                                    sv_split[w_1 * 32 + 24] = (((mask_word >> 24 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 24]);
                                    sv_split[w_1 * 32 + 25] = (((mask_word >> 25 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 25]);
                                    sv_split[w_1 * 32 + 26] = (((mask_word >> 26 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 26]);
                                    sv_split[w_1 * 32 + 27] = (((mask_word >> 27 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 27]);
                                    sv_split[w_1 * 32 + 28] = (((mask_word >> 28 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 28]);
                                    sv_split[w_1 * 32 + 29] = (((mask_word >> 29 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 29]);
                                    sv_split[w_1 * 32 + 30] = (((mask_word >> 30 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 30]);
                                    sv_split[w_1 * 32 + 31] = (((mask_word >> 31 & 1) != 0) ? -CUDART_INF_F : sv_split[w_1 * 32 + 31]);
                                }
                            }
                            float2 _reg_reduce_max2_39 = {-CAKE_INF, -CAKE_INF};
                            row_max_x32_accum(&sv_split[0], _reg_reduce_max2_39);
                            row_max_x32_accum(&sv_split[32], _reg_reduce_max2_39);
                            float _reg_array_reduce_38 = row_max_reduce(_reg_reduce_max2_39);
                            score_tile_max = _reg_array_reduce_38;
                        }
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(s_empty_addr + ((int)((unsigned int)(softmax_tile_cursor + tile_1) % 2)) * 8), "r"(0) : "memory");
                        new_max = max_noftz(new_max, score_tile_max);
                        int _stage_split_pv_p_empty = (int)((unsigned int)(softmax_tile_cursor + tile_1) % 2);
                        int _parity_split_pv_p_empty = (int)((unsigned int)(softmax_tile_cursor + tile_1) / 2 % 2) ^ 1;
                        mbarrier_wait(split_pv_p_empty_addr + (_stage_split_pv_p_empty) * 8, _parity_split_pv_p_empty);
                        float _shfl_xor_sync_40 = __shfl_xor_sync(0xFFFFFFFF, new_max, 16);
                        new_max = max_noftz(new_max, _shfl_xor_sync_40);
                        float delta = __fmaf_rn(row_max_val, softmax_scale_log2, (-new_max) * softmax_scale_log2);
                        float exp_delta = approx_exp2(delta);
                        float acc_scale = ((row_max_val > -CUDART_INF_F) ? exp_delta : 1.0f);
                        smem_stats_max[phase * 128 + stats_row] = acc_scale;
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        mbarrier_arrive(stats_addr + ((int)((unsigned int)(softmax_tile_cursor + tile_1) % 2)) * 8);
                        row_max_val = new_max;
                        float safe_max = ((new_max == -CUDART_INF_F) ? 0.0f : new_max);
                        float max_scaled = safe_max * softmax_scale_log2;
                        float block_sum = 0.0f;
                        if (valid_sparse_cols != 0) {
                            const float2 _fma_b2_41 = {softmax_scale_log2, softmax_scale_log2};
                            const float2 _fma_c2_42 = {8.0f - max_scaled, 8.0f - max_scaled};
                            #pragma unroll
                            for (int _lf = 0; _lf < 32; _lf++)
                                fma_f32x2_inplace(&reinterpret_cast<float2*>(sv_split)[_lf], _fma_b2_41, _fma_c2_42);
                            #pragma unroll
                            for (int _le = 0; _le < 64; _le++) {
                                sv_split[_le] = approx_exp2(sv_split[_le]);
                            }
                            unsigned int _fp8_0[16];
                            {
                                uint32_t _packed;
                                asm volatile("{\n\t"
                                    ".reg .b16 _lo;\n\t"
                                    ".reg .b16 _hi;\n\t"
                                    "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                                    "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                                    "mov.b32 %0, {_lo, _hi};\n\t"
                                    "}"
                                    : "=r"(_packed) : "f"(sv_split[0]), "f"(sv_split[1]),
                                                       "f"(sv_split[2]), "f"(sv_split[3]));
                                _fp8_0[0] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[4]), "f"(sv_split[5]),
                                                       "f"(sv_split[6]), "f"(sv_split[7]));
                                _fp8_0[1] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[8]), "f"(sv_split[9]),
                                                       "f"(sv_split[10]), "f"(sv_split[11]));
                                _fp8_0[2] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[12]), "f"(sv_split[13]),
                                                       "f"(sv_split[14]), "f"(sv_split[15]));
                                _fp8_0[3] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[16]), "f"(sv_split[17]),
                                                       "f"(sv_split[18]), "f"(sv_split[19]));
                                _fp8_0[4] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[20]), "f"(sv_split[21]),
                                                       "f"(sv_split[22]), "f"(sv_split[23]));
                                _fp8_0[5] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[24]), "f"(sv_split[25]),
                                                       "f"(sv_split[26]), "f"(sv_split[27]));
                                _fp8_0[6] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[28]), "f"(sv_split[29]),
                                                       "f"(sv_split[30]), "f"(sv_split[31]));
                                _fp8_0[7] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[32]), "f"(sv_split[33]),
                                                       "f"(sv_split[34]), "f"(sv_split[35]));
                                _fp8_0[8] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[36]), "f"(sv_split[37]),
                                                       "f"(sv_split[38]), "f"(sv_split[39]));
                                _fp8_0[9] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[40]), "f"(sv_split[41]),
                                                       "f"(sv_split[42]), "f"(sv_split[43]));
                                _fp8_0[10] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[44]), "f"(sv_split[45]),
                                                       "f"(sv_split[46]), "f"(sv_split[47]));
                                _fp8_0[11] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[48]), "f"(sv_split[49]),
                                                       "f"(sv_split[50]), "f"(sv_split[51]));
                                _fp8_0[12] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[52]), "f"(sv_split[53]),
                                                       "f"(sv_split[54]), "f"(sv_split[55]));
                                _fp8_0[13] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[56]), "f"(sv_split[57]),
                                                       "f"(sv_split[58]), "f"(sv_split[59]));
                                _fp8_0[14] = _packed;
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
                                    : "=r"(_packed) : "f"(sv_split[60]), "f"(sv_split[61]),
                                                       "f"(sv_split[62]), "f"(sv_split[63]));
                                _fp8_0[15] = _packed;
                            }
                            int p_stage_base = smem_p_fp8_addr + (unsigned int)(phase * 8192);
                            #pragma unroll
                            for (int p_vec = 0; p_vec < 4; p_vec++) {
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((p_stage_base + (my_row * 128 + (n_half * 4 + p_vec) * 16 ^ (my_row * 128 + (n_half * 4 + p_vec) * 16 >> 7 & 7) << 4))), "r"(_fp8_0[p_vec * 4]), "r"(_fp8_0[p_vec * 4 + 1]), "r"(_fp8_0[p_vec * 4 + 2]), "r"(_fp8_0[p_vec * 4 + 3]) : "memory");
                            }
                        } else {
                            int zero_p_stage = smem_p_fp8_addr + (unsigned int)(phase * 8192);
                            #pragma unroll
                            for (int zero_p_vec = 0; zero_p_vec < 4; zero_p_vec++) {
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((zero_p_stage + (my_row * 128 + (n_half * 4 + zero_p_vec) * 16 ^ (my_row * 128 + (n_half * 4 + zero_p_vec) * 16 >> 7 & 7) << 4))), "r"(0), "r"(0), "r"(0), "r"(0) : "memory");
                            }
                        }
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        asm volatile("" ::: "memory");
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                            "}"
                            :: "r"(p_full_addr + ((int)((unsigned int)(softmax_tile_cursor + tile_1) % 2)) * 8), "r"(0) : "memory");
                        asm volatile("" ::: "memory");
                        if (valid_sparse_cols != 0) {
                            const float2* _reg_reduce_src2_44 = reinterpret_cast<const float2*>(&sv_split[0]);
                            float2 _reg_reduce_sum2_44_0 = make_float2(0.0f, 0.0f);
                            float2 _reg_reduce_sum2_44_1 = make_float2(0.0f, 0.0f);
                            float2 _reg_reduce_sum2_44_2 = make_float2(0.0f, 0.0f);
                            float2 _reg_reduce_sum2_44_3 = make_float2(0.0f, 0.0f);
                            #pragma unroll
                            for (int _rr = 0; _rr < 8; _rr++) {
                                add_f32x2_inplace(&_reg_reduce_sum2_44_0, _reg_reduce_src2_44[_rr * 4 + 0]);
                                add_f32x2_inplace(&_reg_reduce_sum2_44_1, _reg_reduce_src2_44[_rr * 4 + 1]);
                                add_f32x2_inplace(&_reg_reduce_sum2_44_2, _reg_reduce_src2_44[_rr * 4 + 2]);
                                add_f32x2_inplace(&_reg_reduce_sum2_44_3, _reg_reduce_src2_44[_rr * 4 + 3]);
                            }
                            add_f32x2_inplace(&_reg_reduce_sum2_44_0, _reg_reduce_sum2_44_1);
                            add_f32x2_inplace(&_reg_reduce_sum2_44_2, _reg_reduce_sum2_44_3);
                            add_f32x2_inplace(&_reg_reduce_sum2_44_0, _reg_reduce_sum2_44_2);
                            float _reg_array_reduce_43 = _reg_reduce_sum2_44_0.x + _reg_reduce_sum2_44_0.y;
                            block_sum = _reg_array_reduce_43;
                        }
                        row_sum_val = __fmaf_rn(row_sum_val, acc_scale, block_sum);
                    }
                    mbarrier_wait(source_sum_empty_addr, _phase_source_sum_empty_0);
                    _phase_source_sum_empty_0 ^= 1;
                    if (has_sinks != 0 && sink_head < num_heads && split_idx_2 == 0 && n_half == 0) {
                        float sink_max = sinks[sink_head] * 1.442695f / softmax_scale_log2;
                        if (row_max_val > -CUDART_INF_F) {
                            float sink_delta = __fmaf_rn(sink_max, softmax_scale_log2, __fmaf_rn(-row_max_val, softmax_scale_log2, 8.0f));
                            float _exp2_45 = approx_exp2(sink_delta);
                            row_sum_val = row_sum_val + _exp2_45;
                        } else {
                            row_max_val = sink_max;
                            row_sum_val = 256.0f;
                        }
                    }
                    smem_stats_sum[stats_row] = row_sum_val;
                    smem_stats_final_max[stats_row] = row_max_val;
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    mbarrier_arrive(sum_ready_addr);
                    softmax_tile_cursor += num_kv_tiles_1;
                }
                mbarrier_wait(source_work_full_addr + (source_work_stage_2) * 8, _phase_source_work_full_2);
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
                    : "r"(work_response_addr + source_work_stage_2 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_4 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_4)
                    : "r"(work_response_addr + source_work_stage_2 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_1_2 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_1_2)
                    : "r"(work_response_addr + source_work_stage_2 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_2_2 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_2_2)
                    : "r"(work_response_addr + source_work_stage_2 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(source_work_empty_addr + (source_work_stage_2) * 8), "r"(0) : "memory");
                source_work_stage_2 += 1;
                if (source_work_stage_2 == 2) { source_work_stage_2 = 0; _phase_source_work_full_2 ^= 1; }
                if (clc_valid_2 == 0) {
                    break;
                }
                source_work_x_2 = clc_ctaid_4 + (unsigned int)cta_rank;
                source_work_z_2 = clc_ctaid_2_2;
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            mbarrier_arrive(tmem_dealloc_addr);
        }
    }
    // ---- Role: correction_wg ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 144;");
        { // correction_wg_main
            float softmax_scale_log2_1 = bmm1_scale[0] * 1.442695f;
            float output_scale = bmm2_scale[0];
            const int wg_dummy_inc_1 = 0;
            int all_num_kv_tiles_3 = (sparse_topk + 128 - 1) / 128;
            const int tmem_row_base_1 = warp % 4 * 16;
            const int n_half_1 = (int)(lane / 16);
            const int my_row_1 = tmem_row_base_1 + lane % 16;
            const int stats_row_1 = n_half_1 * 64 + my_row_1;
            const int corr_row = warp % 4 * 32 << 16;
            int correction_tile_cursor = 0;
            unsigned int source_work_stage_3 = 0;
            unsigned int source_work_x_3 = blockIdx.x;
            unsigned int source_work_z_3 = blockIdx.z;
            unsigned int _phase_sum_ready_0 = 0;
            unsigned int _phase_source_work_full_3 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_2 = 0; work_idx_2 < 514; work_idx_2++) {
                int split_idx_3 = 0;
                int query_idx_3 = source_work_x_3 >> 1;
                int v_chunk_1 = source_work_x_3 & 1;
                split_idx_3 = 0;
                query_idx_3 = source_work_x_3;
                v_chunk_1 = n_half_1;
                int source_work_valid_3 = source_work_z_3 * (unsigned int)max_q_len + source_work_x_3 < (unsigned int)num_query_tokens;
                int mapped_query_idx_3 = source_work_z_3 * (unsigned int)max_q_len + source_work_x_3;
                if (source_work_valid_3 != 0) {
                    int _max_0_3 = ((sparse_topk_lens[mapped_query_idx_3] + sparse_topk_lens_offset) > (0) ? (sparse_topk_lens[mapped_query_idx_3] + sparse_topk_lens_offset) : (0));
                    int active_topk_3 = ((_max_0_3) < (sparse_topk) ? (_max_0_3) : (sparse_topk));
                    int _max_1_3 = ((active_topk_3) > (1) ? (active_topk_3) : (1));
                    all_num_kv_tiles_3 = (_max_1_3 + 128 - 1) / 128;
                    int tiles_per_split_3 = all_num_kv_tiles_3 + 1 - 1;
                    int first_tile_3 = split_idx_3 * tiles_per_split_3;
                    int num_kv_tiles_2 = tiles_per_split_3;
                    int _stage_stats = (int)((unsigned int)correction_tile_cursor % 2);
                    int _parity_stats = (int)((unsigned int)correction_tile_cursor / 2 % 2);
                    mbarrier_wait(stats_addr + (_stage_stats) * 8, _parity_stats);
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(o_empty_addr + 8), "r"(0) : "memory");
                    #pragma unroll 1
                    for (int tile_2 = 1; tile_2 < num_kv_tiles_2; tile_2++) {
                        int pipeline_tile_1 = correction_tile_cursor + tile_2;
                        int phase_1 = pipeline_tile_1 % 2;
                        int _stage_stats_1 = (int)((unsigned int)(correction_tile_cursor + tile_2) % 2);
                        int _parity_stats_1 = (int)((unsigned int)(correction_tile_cursor + tile_2) / 2 % 2);
                        mbarrier_wait(stats_addr + (_stage_stats_1) * 8, _parity_stats_1);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float acc_scale_1 = smem_stats_max[phase_1 * 128 + stats_row_1];
                        int split_prev_output_tile = pipeline_tile_1 - 1;
                        int split_any_rescale = __any_sync(0xFFFFFFFF, acc_scale_1 < 1.0f);
                        #pragma unroll
                        for (int o_stage = 0; o_stage < 2; o_stage++) {
                            int _parity_o_full = (int)((unsigned int)(correction_tile_cursor + tile_2) % 2) ^ 1;
                            uint32_t _mbar_token_5 = mbarrier_try_wait(o_full_addr + (o_stage) * 8, _parity_o_full);
                            int _parity_o_full_1 = (int)((unsigned int)(correction_tile_cursor + tile_2) % 2) ^ 1;
                            mbarrier_wait_token(o_full_addr + (o_stage) * 8, _parity_o_full_1, _mbar_token_5);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            if (split_any_rescale != 0) {
                                int o_base = taddr + 256 + (unsigned int)(o_stage * 128) + (unsigned int)corr_row;
                                #pragma unroll
                                for (int c = 0; c < 128; c += 16) {
                                    float _tmem_load_1[16];
                                    tmem_ld_x16(&_tmem_load_1[0], o_base + c);
                                    const float2 _scale2_2 = {acc_scale_1, acc_scale_1};
                                    #pragma unroll
                                    for (int _ls = 0; _ls < 8; _ls++)
                                        mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_1)[_ls], _scale2_2);
                                    tmem_st_x16_f32(o_base + c, _tmem_load_1);
                                }
                                asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                            }
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile(
                                "{\n\t"
                                ".reg .b32 remAddr32;\n\t"
                                "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                                "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                                "}"
                                :: "r"(o_empty_addr + (o_stage) * 8), "r"(0) : "memory");
                        }
                    }
                    correction_tile_cursor += num_kv_tiles_2;
                    int last_output_tile = correction_tile_cursor - 1;
                    int _parity_o_full_2 = (int)((unsigned int)correction_tile_cursor % 2) ^ 1;
                    uint32_t _mbar_token_6 = mbarrier_try_wait(o_full_addr, _parity_o_full_2);
                    int _parity_o_full_3 = (int)((unsigned int)correction_tile_cursor % 2) ^ 1;
                    mbarrier_wait_token(o_full_addr, _parity_o_full_3, _mbar_token_6);
                    mbarrier_wait(sum_ready_addr, _phase_sum_ready_0);
                    _phase_sum_ready_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    float total_sum = smem_stats_sum[stats_row_1];
                    float final_max = smem_stats_final_max[stats_row_1];
                    mbarrier_arrive(source_sum_empty_addr);
                    float _shfl_xor_sync_3 = __shfl_xor_sync(0xFFFFFFFF, total_sum, 16);
                    total_sum = total_sum + _shfl_xor_sync_3;
                    float _rcp_4 = approx_rcp(total_sum);
                    float inv_sum = ((total_sum > 0.0f) ? _rcp_4 : 0.0f);
                    int head_idx = my_row_1;
                    head_idx = my_row_1;
                    int direct_o_offset = (mapped_query_idx_3 * num_heads + head_idx) * 512 + v_chunk_1 * 256;
                    int partial_o_offset = (mapped_query_idx_3 * num_heads + head_idx + split_idx_3) * 512 + n_half_1 * 256;
                    int o_offset = partial_o_offset;
                    float epi_scale = inv_sum * output_scale;
                    float2 _f2_0 = make_float2(epi_scale, epi_scale);
                    bool epi_hi_1 = (lane & 1) != 0;
                    bool epi_hi_2 = (lane & 2) != 0;
                    int epi_lane_t = lane & 1;
                    int epi_row_base = mapped_query_idx_3 * num_heads;
                    unsigned int epi_packed[32];
                    unsigned int epi_chunk[8];
                    int epi_o_full_tile = correction_tile_cursor - 1;
                    #pragma unroll 1
                    for (int vs = 0; vs < 2; vs++) {
                        int o_base_epi = taddr + 256 + (unsigned int)(vs * 128) + (unsigned int)corr_row;
                        if (vs == 1) {
                            int _parity_o_full_4 = (int)((unsigned int)correction_tile_cursor % 2) ^ 1;
                            uint32_t _mbar_token_7 = mbarrier_try_wait(o_full_addr + 8, _parity_o_full_4);
                            int _parity_o_full_5 = (int)((unsigned int)correction_tile_cursor % 2) ^ 1;
                            mbarrier_wait_token(o_full_addr + 8, _parity_o_full_5, _mbar_token_7);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        #pragma unroll 1
                        for (int c64 = 0; c64 < 128; c64 += 64) {
                            float _tmem_load_2[64];
                            asm volatile(
                                "tcgen05.ld.sync.aligned.32x32b.x64.b32"
                                " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];"
                                : "=f"(_tmem_load_2[0]), "=f"(_tmem_load_2[1]), "=f"(_tmem_load_2[2]), "=f"(_tmem_load_2[3]), "=f"(_tmem_load_2[4]), "=f"(_tmem_load_2[5]), "=f"(_tmem_load_2[6]), "=f"(_tmem_load_2[7]), "=f"(_tmem_load_2[8]), "=f"(_tmem_load_2[9]), "=f"(_tmem_load_2[10]), "=f"(_tmem_load_2[11]), "=f"(_tmem_load_2[12]), "=f"(_tmem_load_2[13]), "=f"(_tmem_load_2[14]), "=f"(_tmem_load_2[15]), "=f"(_tmem_load_2[16]), "=f"(_tmem_load_2[17]), "=f"(_tmem_load_2[18]), "=f"(_tmem_load_2[19]), "=f"(_tmem_load_2[20]), "=f"(_tmem_load_2[21]), "=f"(_tmem_load_2[22]), "=f"(_tmem_load_2[23]), "=f"(_tmem_load_2[24]), "=f"(_tmem_load_2[25]), "=f"(_tmem_load_2[26]), "=f"(_tmem_load_2[27]), "=f"(_tmem_load_2[28]), "=f"(_tmem_load_2[29]), "=f"(_tmem_load_2[30]), "=f"(_tmem_load_2[31]), "=f"(_tmem_load_2[32]), "=f"(_tmem_load_2[33]), "=f"(_tmem_load_2[34]), "=f"(_tmem_load_2[35]), "=f"(_tmem_load_2[36]), "=f"(_tmem_load_2[37]), "=f"(_tmem_load_2[38]), "=f"(_tmem_load_2[39]), "=f"(_tmem_load_2[40]), "=f"(_tmem_load_2[41]), "=f"(_tmem_load_2[42]), "=f"(_tmem_load_2[43]), "=f"(_tmem_load_2[44]), "=f"(_tmem_load_2[45]), "=f"(_tmem_load_2[46]), "=f"(_tmem_load_2[47]), "=f"(_tmem_load_2[48]), "=f"(_tmem_load_2[49]), "=f"(_tmem_load_2[50]), "=f"(_tmem_load_2[51]), "=f"(_tmem_load_2[52]), "=f"(_tmem_load_2[53]), "=f"(_tmem_load_2[54]), "=f"(_tmem_load_2[55]), "=f"(_tmem_load_2[56]), "=f"(_tmem_load_2[57]), "=f"(_tmem_load_2[58]), "=f"(_tmem_load_2[59]), "=f"(_tmem_load_2[60]), "=f"(_tmem_load_2[61]), "=f"(_tmem_load_2[62]), "=f"(_tmem_load_2[63])
                                : "r"(o_base_epi + c64));
                            asm volatile("tcgen05.wait::ld.sync.aligned;");
                            if (vs == 0 && c64 == 64) {
                                asm volatile("tcgen05.fence::before_thread_sync;");
                                asm volatile(
                                    "{\n\t"
                                    ".reg .b32 remAddr32;\n\t"
                                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                                    "}"
                                    :: "r"(o_empty_addr), "r"(0) : "memory");
                            }
                            #pragma unroll
                            for (int i = 0; i < 64; i += 2) {
                                float2 _f32x2_mul_a_5 = make_float2(_tmem_load_2[i], _tmem_load_2[i + 1]);
                                float2 epi_s2;
                                asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*(unsigned long long*)&epi_s2) : "l"(*(const unsigned long long*)&_f32x2_mul_a_5), "l"(*(const unsigned long long*)&_f2_0));
                                _tmem_load_2[i] = epi_s2.x;
                                _tmem_load_2[i + 1] = epi_s2.y;
                            }
                            #pragma unroll
                            for (int _lp = 0; _lp < 32; _lp++) {
                                __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(_tmem_load_2[_lp*2 + 0], _tmem_load_2[_lp*2+1 + 0]));
                                epi_packed[_lp] = *(uint32_t*)&_bf2;
                            }
                            unsigned int _shfl_xor_0 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[0] : epi_packed[8]), 1);
                            epi_packed[0] = ((epi_hi_1) ? _shfl_xor_0 : epi_packed[0]);
                            epi_packed[8] = ((epi_hi_1) ? epi_packed[8] : _shfl_xor_0);
                            unsigned int _shfl_xor_1 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[1] : epi_packed[9]), 1);
                            epi_packed[1] = ((epi_hi_1) ? _shfl_xor_1 : epi_packed[1]);
                            epi_packed[9] = ((epi_hi_1) ? epi_packed[9] : _shfl_xor_1);
                            unsigned int _shfl_xor_2 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[2] : epi_packed[10]), 1);
                            epi_packed[2] = ((epi_hi_1) ? _shfl_xor_2 : epi_packed[2]);
                            epi_packed[10] = ((epi_hi_1) ? epi_packed[10] : _shfl_xor_2);
                            unsigned int _shfl_xor_3 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[3] : epi_packed[11]), 1);
                            epi_packed[3] = ((epi_hi_1) ? _shfl_xor_3 : epi_packed[3]);
                            epi_packed[11] = ((epi_hi_1) ? epi_packed[11] : _shfl_xor_3);
                            unsigned int _shfl_xor_4 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[4] : epi_packed[12]), 1);
                            epi_packed[4] = ((epi_hi_1) ? _shfl_xor_4 : epi_packed[4]);
                            epi_packed[12] = ((epi_hi_1) ? epi_packed[12] : _shfl_xor_4);
                            unsigned int _shfl_xor_5 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[5] : epi_packed[13]), 1);
                            epi_packed[5] = ((epi_hi_1) ? _shfl_xor_5 : epi_packed[5]);
                            epi_packed[13] = ((epi_hi_1) ? epi_packed[13] : _shfl_xor_5);
                            unsigned int _shfl_xor_6 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[6] : epi_packed[14]), 1);
                            epi_packed[6] = ((epi_hi_1) ? _shfl_xor_6 : epi_packed[6]);
                            epi_packed[14] = ((epi_hi_1) ? epi_packed[14] : _shfl_xor_6);
                            unsigned int _shfl_xor_7 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[7] : epi_packed[15]), 1);
                            epi_packed[7] = ((epi_hi_1) ? _shfl_xor_7 : epi_packed[7]);
                            epi_packed[15] = ((epi_hi_1) ? epi_packed[15] : _shfl_xor_7);
                            unsigned int _shfl_xor_8 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[16] : epi_packed[24]), 1);
                            epi_packed[16] = ((epi_hi_1) ? _shfl_xor_8 : epi_packed[16]);
                            epi_packed[24] = ((epi_hi_1) ? epi_packed[24] : _shfl_xor_8);
                            unsigned int _shfl_xor_9 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[17] : epi_packed[25]), 1);
                            epi_packed[17] = ((epi_hi_1) ? _shfl_xor_9 : epi_packed[17]);
                            epi_packed[25] = ((epi_hi_1) ? epi_packed[25] : _shfl_xor_9);
                            unsigned int _shfl_xor_10 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[18] : epi_packed[26]), 1);
                            epi_packed[18] = ((epi_hi_1) ? _shfl_xor_10 : epi_packed[18]);
                            epi_packed[26] = ((epi_hi_1) ? epi_packed[26] : _shfl_xor_10);
                            unsigned int _shfl_xor_11 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[19] : epi_packed[27]), 1);
                            epi_packed[19] = ((epi_hi_1) ? _shfl_xor_11 : epi_packed[19]);
                            epi_packed[27] = ((epi_hi_1) ? epi_packed[27] : _shfl_xor_11);
                            unsigned int _shfl_xor_12 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[20] : epi_packed[28]), 1);
                            epi_packed[20] = ((epi_hi_1) ? _shfl_xor_12 : epi_packed[20]);
                            epi_packed[28] = ((epi_hi_1) ? epi_packed[28] : _shfl_xor_12);
                            unsigned int _shfl_xor_13 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[21] : epi_packed[29]), 1);
                            epi_packed[21] = ((epi_hi_1) ? _shfl_xor_13 : epi_packed[21]);
                            epi_packed[29] = ((epi_hi_1) ? epi_packed[29] : _shfl_xor_13);
                            unsigned int _shfl_xor_14 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[22] : epi_packed[30]), 1);
                            epi_packed[22] = ((epi_hi_1) ? _shfl_xor_14 : epi_packed[22]);
                            epi_packed[30] = ((epi_hi_1) ? epi_packed[30] : _shfl_xor_14);
                            unsigned int _shfl_xor_15 = __shfl_xor_sync(0xFFFFFFFF, ((epi_hi_1) ? epi_packed[23] : epi_packed[31]), 1);
                            epi_packed[23] = ((epi_hi_1) ? _shfl_xor_15 : epi_packed[23]);
                            epi_packed[31] = ((epi_hi_1) ? epi_packed[31] : _shfl_xor_15);
                            epi_chunk[0] = epi_packed[0];
                            epi_chunk[1] = epi_packed[1];
                            epi_chunk[2] = epi_packed[2];
                            epi_chunk[3] = epi_packed[3];
                            epi_chunk[4] = epi_packed[4];
                            epi_chunk[5] = epi_packed[5];
                            epi_chunk[6] = epi_packed[6];
                            epi_chunk[7] = epi_packed[7];
                            if ((head_idx & -2 | 0) < num_heads) {
                                {
                                    const unsigned* _raw_stv8_6 = reinterpret_cast<const unsigned*>(epi_chunk);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(O + ((epi_row_base + (head_idx & -2 | 0)) * 512 + v_chunk_1 * 256 + vs * 128 + c64 + (0 | epi_lane_t) * 16))), "r"(_raw_stv8_6[0]), "r"(_raw_stv8_6[1]), "r"(_raw_stv8_6[2]), "r"(_raw_stv8_6[3]), "r"(_raw_stv8_6[4]), "r"(_raw_stv8_6[5]), "r"(_raw_stv8_6[6]), "r"(_raw_stv8_6[7]) : "memory");
                                }
                            }
                            epi_chunk[0] = epi_packed[8];
                            epi_chunk[1] = epi_packed[9];
                            epi_chunk[2] = epi_packed[10];
                            epi_chunk[3] = epi_packed[11];
                            epi_chunk[4] = epi_packed[12];
                            epi_chunk[5] = epi_packed[13];
                            epi_chunk[6] = epi_packed[14];
                            epi_chunk[7] = epi_packed[15];
                            if ((head_idx & -2 | 1) < num_heads) {
                                {
                                    const unsigned* _raw_stv8_7 = reinterpret_cast<const unsigned*>(epi_chunk);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(O + ((epi_row_base + (head_idx & -2 | 1)) * 512 + v_chunk_1 * 256 + vs * 128 + c64 + (0 | epi_lane_t) * 16))), "r"(_raw_stv8_7[0]), "r"(_raw_stv8_7[1]), "r"(_raw_stv8_7[2]), "r"(_raw_stv8_7[3]), "r"(_raw_stv8_7[4]), "r"(_raw_stv8_7[5]), "r"(_raw_stv8_7[6]), "r"(_raw_stv8_7[7]) : "memory");
                                }
                            }
                            epi_chunk[0] = epi_packed[16];
                            epi_chunk[1] = epi_packed[17];
                            epi_chunk[2] = epi_packed[18];
                            epi_chunk[3] = epi_packed[19];
                            epi_chunk[4] = epi_packed[20];
                            epi_chunk[5] = epi_packed[21];
                            epi_chunk[6] = epi_packed[22];
                            epi_chunk[7] = epi_packed[23];
                            if ((head_idx & -2 | 0) < num_heads) {
                                {
                                    const unsigned* _raw_stv8_8 = reinterpret_cast<const unsigned*>(epi_chunk);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(O + ((epi_row_base + (head_idx & -2 | 0)) * 512 + v_chunk_1 * 256 + vs * 128 + c64 + (2 | epi_lane_t) * 16))), "r"(_raw_stv8_8[0]), "r"(_raw_stv8_8[1]), "r"(_raw_stv8_8[2]), "r"(_raw_stv8_8[3]), "r"(_raw_stv8_8[4]), "r"(_raw_stv8_8[5]), "r"(_raw_stv8_8[6]), "r"(_raw_stv8_8[7]) : "memory");
                                }
                            }
                            epi_chunk[0] = epi_packed[24];
                            epi_chunk[1] = epi_packed[25];
                            epi_chunk[2] = epi_packed[26];
                            epi_chunk[3] = epi_packed[27];
                            epi_chunk[4] = epi_packed[28];
                            epi_chunk[5] = epi_packed[29];
                            epi_chunk[6] = epi_packed[30];
                            epi_chunk[7] = epi_packed[31];
                            if ((head_idx & -2 | 1) < num_heads) {
                                {
                                    const unsigned* _raw_stv8_9 = reinterpret_cast<const unsigned*>(epi_chunk);
                                    asm volatile(
                                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                                        :: "l"((void*)(O + ((epi_row_base + (head_idx & -2 | 1)) * 512 + v_chunk_1 * 256 + vs * 128 + c64 + (2 | epi_lane_t) * 16))), "r"(_raw_stv8_9[0]), "r"(_raw_stv8_9[1]), "r"(_raw_stv8_9[2]), "r"(_raw_stv8_9[3]), "r"(_raw_stv8_9[4]), "r"(_raw_stv8_9[5]), "r"(_raw_stv8_9[6]), "r"(_raw_stv8_9[7]) : "memory");
                                }
                            }
                        }
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                }
                mbarrier_wait(source_work_full_addr + (source_work_stage_3) * 8, _phase_source_work_full_3);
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
                    : "r"(work_response_addr + source_work_stage_3 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_5 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_5)
                    : "r"(work_response_addr + source_work_stage_3 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_1_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_1_3)
                    : "r"(work_response_addr + source_work_stage_3 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_2_3 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_2_3)
                    : "r"(work_response_addr + source_work_stage_3 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(source_work_empty_addr + (source_work_stage_3) * 8), "r"(0) : "memory");
                source_work_stage_3 += 1;
                if (source_work_stage_3 == 2) { source_work_stage_3 = 0; _phase_source_work_full_3 ^= 1; }
                if (clc_valid_3 == 0) {
                    break;
                }
                source_work_x_3 = clc_ctaid_5 + (unsigned int)cta_rank;
                source_work_z_3 = clc_ctaid_2_3;
            }
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            asm volatile("tcgen05.fence::before_thread_sync;");
            mbarrier_arrive(tmem_dealloc_addr);
        }
    }
    // ---- Role: mma_warp ----
    if (warp == 8) {
        { // mma_warp_main
            const int wg2_dummy_1 = 0;
            int all_num_kv_tiles_4 = (sparse_topk + 128 - 1) / 128;
            unsigned int mma_k_stage = 0;
            unsigned int mma_v_stage = 0;
            unsigned int mma_kv_stage = 0;
            int mma_tile_cursor = 0;
            unsigned int source_work_stage_4 = 0;
            unsigned int source_work_x_4 = blockIdx.x;
            unsigned int source_work_z_4 = blockIdx.z;
            if (cta_rank == 0) {
                uint32_t _mbar_token_0_0 = mbarrier_try_wait(s_empty_addr, 1);
                mbarrier_wait_token(s_empty_addr, 1, _mbar_token_0_0);
                uint32_t _mbar_token_0_1 = mbarrier_try_wait(s_empty_addr + 8, 1);
                mbarrier_wait_token(s_empty_addr + 8, 1, _mbar_token_0_1);
            }
            unsigned int _phase_q_full_0 = 0;
            unsigned int _phase_k_full = 0;
            unsigned int _phase_source_work_full_4 = 0;
            #pragma unroll 1
            for (unsigned int work_idx_3 = 0; work_idx_3 < 514; work_idx_3++) {
                int split_idx_4 = 0;
                split_idx_4 = 0;
                int query_idx_4 = source_work_x_4;
                int source_work_valid_4 = source_work_z_4 * (unsigned int)max_q_len + source_work_x_4 < (unsigned int)num_query_tokens;
                int mapped_query_idx_4 = source_work_z_4 * (unsigned int)max_q_len + source_work_x_4;
                if (source_work_valid_4 != 0) {
                    int _max_0_4 = ((sparse_topk_lens[mapped_query_idx_4] + sparse_topk_lens_offset) > (0) ? (sparse_topk_lens[mapped_query_idx_4] + sparse_topk_lens_offset) : (0));
                    int active_topk_4 = ((_max_0_4) < (sparse_topk) ? (_max_0_4) : (sparse_topk));
                    int _max_1_4 = ((active_topk_4) > (1) ? (active_topk_4) : (1));
                    all_num_kv_tiles_4 = (_max_1_4 + 128 - 1) / 128;
                    int tiles_per_split_4 = all_num_kv_tiles_4 + 1 - 1;
                    int first_tile_4 = split_idx_4 * tiles_per_split_4;
                    int num_kv_tiles_3 = tiles_per_split_4;
                    if (cta_rank == 0) {
                        mbarrier_wait(q_full_addr, _phase_q_full_0);
                        _phase_q_full_0 ^= 1;
                    }
                    int first_pv = 1;
                    int first_pipeline_tile = mma_tile_cursor;
                    int first_phase = first_pipeline_tile & 1;
                    int first_score_col = ((first_phase != 0) ? 128 : 0);
                    if (cta_rank == 0) {
                        mbarrier_wait(k_full_addr + (mma_k_stage) * 8, _phase_k_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int mma_a_lo = (((smem_q_full_addr) >> 4) & 0x3FFF) + (0) * 2048;
                        int mma_b_lo = (((smem_k_full_addr) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                        {
                            uint64_t _mma_ss_a_desc_2 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo);
                            uint64_t _mma_ss_b_desc_2 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69206032, 0);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_2, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_2, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_2, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69206032, 1);
                            }
                        }
                        int mma_a_lo_1_0 = (((smem_q_full_addr + 8192) >> 4) & 0x3FFF) + (0) * 2048;
                        int mma_b_lo_1_0 = (((smem_k_full_addr + 16384) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                        {
                            uint64_t _mma_ss_a_desc_3 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_0);
                            uint64_t _mma_ss_b_desc_3 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_0);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_3, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_3, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_3, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69206032, 1);
                            }
                        }
                        int mma_a_lo_1_1 = (((smem_q_full_addr + 16384) >> 4) & 0x3FFF) + (0) * 2048;
                        int mma_b_lo_1_1 = (((smem_k_full_addr + 32768) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                        {
                            uint64_t _mma_ss_a_desc_4 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_1);
                            uint64_t _mma_ss_b_desc_4 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_1);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_4, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_4, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_4, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69206032, 1);
                            }
                        }
                        int mma_a_lo_1_2 = (((smem_q_full_addr + 24576) >> 4) & 0x3FFF) + (0) * 2048;
                        int mma_b_lo_1_2 = (((smem_k_full_addr + 49152) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                        {
                            uint64_t _mma_ss_a_desc_5 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_2);
                            uint64_t _mma_ss_b_desc_5 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_2);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_5, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_5, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69206032, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_5, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_tmem_scratch + (first_score_col)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69206032, 1);
                            }
                        }
                        elect_commit(k_empty_addr + (mma_k_stage) * 8);
                        mma_k_stage += 1;
                        if (mma_k_stage == 2) { mma_k_stage = 0; _phase_k_full ^= 1; }
                        elect_commit(s_full_addr + ((int)((unsigned int)mma_tile_cursor % 2)) * 8);
                    }
                    #pragma unroll 1
                    for (int tile_3 = 1; tile_3 < num_kv_tiles_3; tile_3++) {
                        int pipeline_tile_2 = mma_tile_cursor + tile_3;
                        int phase_2 = pipeline_tile_2 & 1;
                        int score_col = ((phase_2 != 0) ? 128 : 0);
                        if (cta_rank == 0) {
                            mbarrier_wait(k_full_addr + (mma_k_stage) * 8, _phase_k_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int mma_a_lo_1 = (((smem_q_full_addr) >> 4) & 0x3FFF) + (0) * 2048;
                            int mma_b_lo_1 = (((smem_k_full_addr) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_6 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1);
                                uint64_t _mma_ss_b_desc_6 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 69206032, 0);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_6, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_6, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_6, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_6, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_6, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_6, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 69206032, 1);
                                }
                            }
                            int mma_a_lo_1_3 = (((smem_q_full_addr + 8192) >> 4) & 0x3FFF) + (0) * 2048;
                            int mma_b_lo_1_3 = (((smem_k_full_addr + 16384) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_7 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_3);
                                uint64_t _mma_ss_b_desc_7 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_3);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_7, _mma_ss_b_desc_7, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_7, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_7, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_7, _mma_ss_b_desc_7, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_7, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_7, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_7, _mma_ss_b_desc_7, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_7, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_7, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_7, _mma_ss_b_desc_7, 69206032, 1);
                                }
                            }
                            int mma_a_lo_1_4 = (((smem_q_full_addr + 16384) >> 4) & 0x3FFF) + (0) * 2048;
                            int mma_b_lo_1_4 = (((smem_k_full_addr + 32768) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_8 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_4);
                                uint64_t _mma_ss_b_desc_8 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_4);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_8, _mma_ss_b_desc_8, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_8, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_8, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_8, _mma_ss_b_desc_8, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_8, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_8, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_8, _mma_ss_b_desc_8, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_8, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_8, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_8, _mma_ss_b_desc_8, 69206032, 1);
                                }
                            }
                            int mma_a_lo_1_5 = (((smem_q_full_addr + 24576) >> 4) & 0x3FFF) + (0) * 2048;
                            int mma_b_lo_1_5 = (((smem_k_full_addr + 49152) >> 4) & 0x3FFF) + (mma_k_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_9 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_5);
                                uint64_t _mma_ss_b_desc_9 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_5);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_9, _mma_ss_b_desc_9, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_9, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_9, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_9, _mma_ss_b_desc_9, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_9, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_9, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_9, _mma_ss_b_desc_9, 69206032, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_9, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_9, 2U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (score_col)), _mma_ss_a_desc_9, _mma_ss_b_desc_9, 69206032, 1);
                                }
                            }
                            elect_commit(k_empty_addr + (mma_k_stage) * 8);
                            mma_k_stage += 1;
                            if (mma_k_stage == 2) { mma_k_stage = 0; _phase_k_full ^= 1; }
                            elect_commit(s_full_addr + ((int)((unsigned int)(mma_tile_cursor + tile_3) % 2)) * 8);
                            int next_s_tile = pipeline_tile_2 + 1;
                            int _stage_s_empty = (int)((unsigned int)(mma_tile_cursor + tile_3 + 1) % 2);
                            int _parity_s_empty = (int)((unsigned int)(mma_tile_cursor + tile_3 + 1) / 2 % 2) ^ 1;
                            uint32_t _mbar_token_2 = mbarrier_try_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                            int _stage_s_empty_1 = (int)((unsigned int)(mma_tile_cursor + tile_3 + 1) % 2);
                            int _parity_s_empty_1 = (int)((unsigned int)(mma_tile_cursor + tile_3 + 1) / 2 % 2) ^ 1;
                            mbarrier_wait_token(s_empty_addr + (_stage_s_empty_1) * 8, _parity_s_empty_1, _mbar_token_2);
                        }
                    }
                    elect_commit(q_empty_addr);
                    mma_tile_cursor += num_kv_tiles_3;
                    int last_pipeline_tile = mma_tile_cursor - 1;
                    int last_phase = last_pipeline_tile & 1;
                    int final_s_tile = last_pipeline_tile + 2;
                    if (cta_rank == 0) {
                        int _stage_s_empty_2 = (int)((unsigned int)(mma_tile_cursor - 1 + 2) % 2);
                        int _parity_s_empty_2 = (int)((unsigned int)(mma_tile_cursor - 1 + 2) / 2 % 2) ^ 1;
                        uint32_t _mbar_token_3 = mbarrier_try_wait(s_empty_addr + (_stage_s_empty_2) * 8, _parity_s_empty_2);
                        int _stage_s_empty_3 = (int)((unsigned int)(mma_tile_cursor - 1 + 2) % 2);
                        int _parity_s_empty_3 = (int)((unsigned int)(mma_tile_cursor - 1 + 2) / 2 % 2) ^ 1;
                        mbarrier_wait_token(s_empty_addr + (_stage_s_empty_3) * 8, _parity_s_empty_3, _mbar_token_3);
                    }
                }
                mbarrier_wait(source_work_full_addr + (source_work_stage_4) * 8, _phase_source_work_full_4);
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
                    : "r"(work_response_addr + source_work_stage_4 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_6 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_6)
                    : "r"(work_response_addr + source_work_stage_4 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_1_4 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_1_4)
                    : "r"(work_response_addr + source_work_stage_4 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_2_4 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_2_4)
                    : "r"(work_response_addr + source_work_stage_4 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(source_work_empty_addr + (source_work_stage_4) * 8), "r"(0) : "memory");
                source_work_stage_4 += 1;
                if (source_work_stage_4 == 2) { source_work_stage_4 = 0; _phase_source_work_full_4 ^= 1; }
                if (clc_valid_4 == 0) {
                    break;
                }
                source_work_x_4 = clc_ctaid_6 + (unsigned int)cta_rank;
                source_work_z_4 = clc_ctaid_2_4;
            }
            mbarrier_arrive(tmem_dealloc_addr);
            unsigned int _phase_tmem_dealloc_0 = 0;
            mbarrier_wait(tmem_dealloc_addr, _phase_tmem_dealloc_0);
            _phase_tmem_dealloc_0 ^= 1;
            asm volatile("tcgen05.fence::after_thread_sync;");
            asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
        }
    }
    // ---- Role: scheduler ----
    if (warp == 10) {
        { // scheduler_main
            const int wg2_dummy_2 = 0;
            unsigned int source_work_stage_5 = 0;
            unsigned int source_throttle_stage_1 = 0;
            unsigned int _phase_q_empty_0 = 1;
            unsigned int _phase_source_throttle_full = 0;
            unsigned int _phase_source_work_empty = 1;
            unsigned int _phase_source_work_full_5 = 0;
            if (cta_rank == 0) {
                unsigned int sched_first_x = blockIdx.x;
                unsigned int sched_first_z = blockIdx.z;
                int sched_first_valid = sched_first_z * (unsigned int)max_q_len + sched_first_x < (unsigned int)num_query_tokens;
                if (sched_first_valid != 0) {
                    int sched_first_query = sched_first_z * (unsigned int)max_q_len + sched_first_x;
                    mbarrier_wait(q_empty_addr, _phase_q_empty_0);
                    _phase_q_empty_0 ^= 1;
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(q_full_addr, 32768);
                        #pragma unroll
                        for (int q_stage = 0; q_stage < 4; q_stage++) {
                            tma_4d_gmem2smem(smem_q_full_addr + (unsigned int)(q_stage * 8192), (&tmap_q), 0, 0, q_stage, sched_first_query, q_full_addr);
                        }
                    }
                }
                #pragma unroll 1
                for (unsigned int _source_work = 0; _source_work < 514; _source_work++) {
                    mbarrier_wait(source_throttle_full_addr + (source_throttle_stage_1) * 8, _phase_source_throttle_full);
                    mbarrier_arrive(source_throttle_empty_addr + (source_throttle_stage_1) * 8);
                    source_throttle_stage_1 += 1;
                    if (source_throttle_stage_1 == 2) { source_throttle_stage_1 = 0; _phase_source_throttle_full ^= 1; }
                    mbarrier_wait(source_work_empty_addr + (source_work_stage_5) * 8, _phase_source_work_empty);
                    if (lane < 1) {
                        asm volatile(
                            "{\n\t"
                            ".reg .b32 remAddr32;\n\t"
                            "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                            "mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [remAddr32], %2;\n\t"
                            "}"
                            :: "r"(source_work_full_addr + (source_work_stage_5) * 8), "r"(lane), "r"((uint32_t)(16)) : "memory");
                    }
                    if (elect_sync()) {
                        asm volatile(
                            "fence.proxy.async.shared::cta;\n\t"
                            "clusterlaunchcontrol.try_cancel.async.shared::cta"
                                ".mbarrier::complete_tx::bytes.b128"
                                " [%0], [%1];"
                            :: "r"(work_response_addr + source_work_stage_5 * 16 + 0 * 16), "r"(source_work_full_addr + source_work_stage_5 * 8)
                            : "memory");
                    }
                    mbarrier_wait(source_work_full_addr + (source_work_stage_5) * 8, _phase_source_work_full_5);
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
                        : "r"(work_response_addr + source_work_stage_5 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid_7 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid_7)
                        : "r"(work_response_addr + source_work_stage_5 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid_1_5 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid_1_5)
                        : "r"(work_response_addr + source_work_stage_5 * 16 + 0 * 16)
                        : "memory");
                    uint32_t clc_ctaid_2_5 = 0;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.shared.b128 clc_r, [%1];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                        "}\n"
                        : "+r"(clc_ctaid_2_5)
                        : "r"(work_response_addr + source_work_stage_5 * 16 + 0 * 16)
                        : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    source_work_stage_5 += 1;
                    if (source_work_stage_5 == 2) { source_work_stage_5 = 0; _phase_source_work_empty ^= 1; _phase_source_work_full_5 ^= 1; }
                    unsigned int sched_next_x = clc_ctaid_7 + (unsigned int)cta_rank;
                    unsigned int sched_next_z = clc_ctaid_2_5;
                    int sched_next_valid = sched_next_z * (unsigned int)max_q_len + sched_next_x < (unsigned int)num_query_tokens;
                    if (clc_valid_5 != 0 && sched_next_valid != 0) {
                        int sched_next_query = sched_next_z * (unsigned int)max_q_len + sched_next_x;
                        mbarrier_wait(q_empty_addr, _phase_q_empty_0);
                        _phase_q_empty_0 ^= 1;
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(q_full_addr, 32768);
                            #pragma unroll
                            for (int q_stage_1 = 0; q_stage_1 < 4; q_stage_1++) {
                                tma_4d_gmem2smem(smem_q_full_addr + (unsigned int)(q_stage_1 * 8192), (&tmap_q), 0, 0, q_stage_1, sched_next_query, q_full_addr);
                            }
                        }
                    }
                    if (clc_valid_5 == 0) {
                        break;
                    }
                }
                #pragma unroll
                for (unsigned int _source_tail = 0; _source_tail < 2; _source_tail++) {
                    mbarrier_wait(source_work_empty_addr + (source_work_stage_5) * 8, _phase_source_work_empty);
                    source_work_stage_5 += 1;
                    if (source_work_stage_5 == 2) { source_work_stage_5 = 0; _phase_source_work_empty ^= 1; _phase_source_work_full_5 ^= 1; }
                }
            }
        }
    }
    // ---- Role: padding ----
    if (warp == 11) {
        { // padding_main
            const int wg3_dummy = 0;
            unsigned int source_work_stage_6 = 0;
            unsigned int source_work_x_5 = blockIdx.x;
            unsigned int source_work_z_5 = blockIdx.z;
            int pv_tile_cursor = 0;
            unsigned int _phase_source_work_full_6 = 0;
            #pragma unroll 1
            for (unsigned int _pv_work = 0; _pv_work < 514; _pv_work++) {
                int pv_valid = source_work_z_5 * (unsigned int)max_q_len + source_work_x_5 < (unsigned int)num_query_tokens;
                if (pv_valid != 0) {
                    int pv_query = source_work_z_5 * (unsigned int)max_q_len + source_work_x_5;
                    int _max_0_5 = ((sparse_topk_lens[pv_query] + sparse_topk_lens_offset) > (0) ? (sparse_topk_lens[pv_query] + sparse_topk_lens_offset) : (0));
                    int pv_active = ((_max_0_5) < (sparse_topk) ? (_max_0_5) : (sparse_topk));
                    int _max_1_5 = ((pv_active) > (1) ? (pv_active) : (1));
                    int pv_tiles = (_max_1_5 + 128 - 1) / 128;
                    int pv_first = 1;
                    #pragma unroll 1
                    for (int pv_tile = 0; pv_tile < pv_tiles; pv_tile++) {
                        int pv_cursor = pv_tile_cursor + pv_tile;
                        int pv_phase = pv_cursor & 1;
                        unsigned int pv_v_stage = pv_cursor % 2;
                        if (cta_rank == 0) {
                            int _stage_p_full = (int)((unsigned int)(pv_tile_cursor + pv_tile) % 2);
                            int _parity_p_full = (int)((unsigned int)(pv_tile_cursor + pv_tile) / 2 % 2);
                            mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                            int _parity_o_empty = (int)((unsigned int)(pv_tile_cursor + pv_tile) % 2) ^ 1;
                            mbarrier_wait(o_empty_addr, _parity_o_empty);
                            int _stage_k_full = (int)((unsigned int)(pv_tile_cursor + pv_tile) % 2);
                            int _parity_k_full = (int)((unsigned int)(pv_tile_cursor + pv_tile) / 2 % 2);
                            mbarrier_wait(k_full_addr + (_stage_k_full) * 8, _parity_k_full);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int mma_a_lo_2 = (((smem_p_fp8_addr) >> 4) & 0x3FFF) + (pv_phase) * 512;
                            int mma_b_lo_2 = ((((smem_v_full_addr) >> 4) & 0x3FFF) | 0x4000000) + (pv_v_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_2 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_2);
                                uint64_t _mma_ss_b_desc_2 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_2);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (256)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69271568, ((pv_first) ? 0 : 1));
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_2, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (256)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_2, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (256)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_2, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (256)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 69271568, 1);
                                }
                            }
                            int mma_a_lo_1_6 = (((smem_p_fp8_addr) >> 4) & 0x3FFF) + (pv_phase) * 512;
                            int mma_b_lo_1_6 = ((((smem_v_full_addr + 32768) >> 4) & 0x3FFF) | 0x4000000) + (pv_v_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_3 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_6);
                                uint64_t _mma_ss_b_desc_3 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_6);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048832)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69271568, ((pv_first) ? 0 : 1));
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_3, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048832)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_3, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048832)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_3, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048832)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 69271568, 1);
                                }
                            }
                            elect_commit(o_full_addr);
                            int _parity_o_empty_1 = (int)((unsigned int)(pv_tile_cursor + pv_tile) % 2);
                            mbarrier_wait(o_empty_addr + 8, _parity_o_empty_1);
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            int mma_a_lo_0 = (((smem_p_fp8_addr) >> 4) & 0x3FFF) + (pv_phase) * 512;
                            int mma_b_lo_0 = ((((smem_v_full_addr + 16384) >> 4) & 0x3FFF) | 0x4000000) + (pv_v_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_4 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_0);
                                uint64_t _mma_ss_b_desc_4 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_0);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (384)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69271568, ((pv_first) ? 0 : 1));
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_4, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (384)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_4, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (384)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_4, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (384)), _mma_ss_a_desc_4, _mma_ss_b_desc_4, 69271568, 1);
                                }
                            }
                            int mma_a_lo_1_6_1 = (((smem_p_fp8_addr) >> 4) & 0x3FFF) + (pv_phase) * 512;
                            int mma_b_lo_1_6_1 = ((((smem_v_full_addr + 49152) >> 4) & 0x3FFF) | 0x4000000) + (pv_v_stage) * 4096;
                            {
                                uint64_t _mma_ss_a_desc_5 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_a_lo_1_6_1);
                                uint64_t _mma_ss_b_desc_5 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(mma_b_lo_1_6_1);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048960)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69271568, ((pv_first) ? 0 : 1));
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_5, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048960)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_5, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048960)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69271568, 1);
                                }
                                incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                                incr_smem_desc_lo(_mma_ss_b_desc_5, 256U);
                                if (elect_sync()) {
                                    tcgen05_mma_f8f6f4((tmem_tmem_scratch + (1048960)), _mma_ss_a_desc_5, _mma_ss_b_desc_5, 69271568, 1);
                                }
                            }
                            elect_commit(o_full_addr + 8);
                            elect_commit(k_empty_addr + ((int)((unsigned int)(pv_tile_cursor + pv_tile) % 2)) * 8);
                            elect_commit(split_pv_p_empty_addr + ((int)((unsigned int)(pv_tile_cursor + pv_tile) % 2)) * 8);
                        }
                        pv_first = 0;
                    }
                    pv_tile_cursor += pv_tiles;
                }
                mbarrier_wait(source_work_full_addr + (source_work_stage_6) * 8, _phase_source_work_full_6);
                uint32_t clc_valid_6 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %0, 1, 0, p1;\n\t"
                    "}\n"
                    : "=r"(clc_valid_6)
                    : "r"(work_response_addr + source_work_stage_6 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_8 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_8)
                    : "r"(work_response_addr + source_work_stage_6 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_1_6 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_1_6)
                    : "r"(work_response_addr + source_work_stage_6 * 16 + 0 * 16)
                    : "memory");
                uint32_t clc_ctaid_2_6 = 0;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.shared.b128 clc_r, [%1];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %0, clc_r;\n\t"
                    "}\n"
                    : "+r"(clc_ctaid_2_6)
                    : "r"(work_response_addr + source_work_stage_6 * 16 + 0 * 16)
                    : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(source_work_empty_addr + (source_work_stage_6) * 8), "r"(0) : "memory");
                source_work_stage_6 += 1;
                if (source_work_stage_6 == 2) { source_work_stage_6 = 0; _phase_source_work_full_6 ^= 1; }
                if (clc_valid_6 == 0) {
                    break;
                }
                source_work_x_5 = clc_ctaid_8 + (unsigned int)cta_rank;
                source_work_z_5 = clc_ctaid_2_6;
            }
            mbarrier_arrive(tmem_dealloc_addr);
        }
    }

    // Cleanup
}

} // extern "C"
