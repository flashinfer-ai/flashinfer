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

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    float2 r;
    asm("add.rn.ftz.f32x2 %0, %1, %2;"
        : "=l"(*(unsigned long long*)&r)
        : "l"(*(unsigned long long*)&a), "l"(*(unsigned long long*)&b));
    return r;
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




__device__ __forceinline__ void tma_3d_gmem2smem(
    int dst, const void *tmap_ptr, int x, int y, int z, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global"
        ".mbarrier::complete_tx::bytes"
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

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) void
kernel_cake_deco_fp8_attention_5a0884ea76211179c3c6(const __grid_constant__ CUtensorMap Q8, const __grid_constant__ CUtensorMap QC8, const __grid_constant__ CUtensorMap K8, const __grid_constant__ CUtensorMap KC8, const __grid_constant__ CUtensorMap V8, const __grid_constant__ CUtensorMap O, __nv_bfloat16* __restrict__ O_ptr, float* __restrict__ q_scale, float* __restrict__ k_scale, float* __restrict__ v_scale, float* __restrict__ v_mean_head, int* __restrict__ cu_seqlens_q, int* __restrict__ cu_seqlens_kv, int seqlen_q, int seqlen_kv, int num_q_heads, int num_kv_heads, int num_q_blocks, int num_kv_blocks, int num_work, int is_causal, int is_varlen, int o_stride_b, int o_stride_s, int o_stride_h, float softmax_scale_log2)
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
    #define k_full_addr (mbar_base + 32)
    #define k_empty_addr (mbar_base + 48)
    #define v_full_addr (mbar_base + 64)
    #define v_empty_addr (mbar_base + 80)
    #define s_full_addr (mbar_base + 96)
    #define p_full_addr (mbar_base + 112)
    #define p_full_2_addr (mbar_base + 128)
    #define o_full_addr (mbar_base + 144)
    #define scale_full_addr (mbar_base + 160)
    #define stats_full_addr (mbar_base + 176)
    #define score_reuse_addr (mbar_base + 192)
    #define epi_full_addr (mbar_base + 208)
    #define epi_empty_addr (mbar_base + 240)
    #define clc_full_addr (mbar_base + 256)
    #define clc_empty_addr (mbar_base + 264)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;

    const int cta_rank = 0;

    // Prologue
    uint8_t* smem_q = reinterpret_cast<uint8_t*>(smem_raw + 1024);
    const int smem_q_addr = smem + 1024;
    uint8_t* smem_k = reinterpret_cast<uint8_t*>(smem_raw + 33792);
    const int smem_k_addr = smem + 33792;
    uint8_t* smem_v = reinterpret_cast<uint8_t*>(smem_raw + 66560);
    const int smem_v_addr = smem + 66560;
    __nv_bfloat16* smem_o00 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 99328);
    const int smem_o00_addr = smem + 99328;
    __nv_bfloat16* smem_o01 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 115712);
    const int smem_o01_addr = smem + 115712;
    __nv_bfloat16* smem_o10 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 132096);
    const int smem_o10_addr = smem + 132096;
    __nv_bfloat16* smem_o11 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 148480);
    const int smem_o11_addr = smem + 148480;
    unsigned int* clc_payload = reinterpret_cast<unsigned int*>(smem_raw + 164864);
    const int clc_payload_addr = smem + 164864;
    uint8_t* smem_qc = reinterpret_cast<uint8_t*>(smem_raw + 164992);
    const int smem_qc_addr = smem + 164992;
    uint8_t* smem_kc = reinterpret_cast<uint8_t*>(smem_raw + 181376);
    const int smem_kc_addr = smem + 181376;

    // Mbarrier init (34 barriers at smem_raw[0..272))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_full: 2 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            mbarrier_init(smem + 8, 1);
            // q_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 16, 1);
            mbarrier_init(smem + 24, 1);
            // --- pipeline 'kv' ---
            // k_full: 2 barriers, init_count=1
            mbarrier_init(smem + 32, 1);
            mbarrier_init(smem + 40, 1);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 48, 1);
            mbarrier_init(smem + 56, 1);
            // v_full: 2 barriers, init_count=1
            mbarrier_init(smem + 64, 1);
            mbarrier_init(smem + 72, 1);
            // v_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 80, 1);
            mbarrier_init(smem + 88, 1);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 96, 1);
            mbarrier_init(smem + 104, 1);
            // p_full: 2 barriers, init_count=256
            mbarrier_init(smem + 112, 256);
            mbarrier_init(smem + 120, 256);
            // p_full_2: 2 barriers, init_count=128
            mbarrier_init(smem + 128, 128);
            mbarrier_init(smem + 136, 128);
            // o_full: 2 barriers, init_count=1
            mbarrier_init(smem + 144, 1);
            mbarrier_init(smem + 152, 1);
            // scale_full: 2 barriers, init_count=128
            mbarrier_init(smem + 160, 128);
            mbarrier_init(smem + 168, 128);
            // stats_full: 2 barriers, init_count=128
            mbarrier_init(smem + 176, 128);
            mbarrier_init(smem + 184, 128);
            // score_reuse: 2 barriers, init_count=128
            mbarrier_init(smem + 192, 128);
            mbarrier_init(smem + 200, 128);
            // epi_full: 4 barriers, init_count=128
            mbarrier_init(smem + 208, 128);
            mbarrier_init(smem + 216, 128);
            mbarrier_init(smem + 224, 128);
            mbarrier_init(smem + 232, 128);
            // epi_empty: 2 barriers, init_count=32
            mbarrier_init(smem + 240, 32);
            mbarrier_init(smem + 248, 32);
            // --- pipeline 'clc_pipe' ---
            // clc_full: 1 barriers, init_count=1
            mbarrier_init(smem + 256, 1);
            // clc_empty: 1 barriers, init_count=15
            mbarrier_init(smem + 264, 15);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 272);
    if (warp == 0) {
        int _tmem_hold = smem + 272;
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem_scores = taddr;
    const unsigned int tmem_probs_0 = taddr + 64;
    const unsigned int tmem_probs_1 = taddr + 192;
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
            unsigned int stage = make_warp_uniform(warp / 4);
            int s_addr = taddr + stage * 128 + (unsigned int)(warp % 4 * 32 << 16);
            unsigned int work = blockIdx.x;
            unsigned int _phase_epi_empty_0 = 1;
            unsigned int _phase_s_full = 0;
            unsigned int _phase_clc_full = 0;
            #pragma unroll 1
            for (unsigned int work_iter = 0; work_iter < num_work; work_iter++) {
                unsigned int q_tiles = ((seqlen_q > 0) ? (unsigned int)((seqlen_q + 255) / 256) : 1);
                unsigned int q_tile = work % q_tiles;
                unsigned int bh_q = work / q_tiles;
                int batch = (int)bh_q / num_q_heads;
                int h_q = (int)bh_q % num_q_heads;
                int group = num_q_heads / num_kv_heads;
                unsigned int bh_kv = (unsigned int)(batch * num_kv_heads + h_q / group);
                int q_start = ((is_varlen != 0) ? cu_seqlens_q[batch] : 0);
                int s_q = ((is_varlen != 0) ? cu_seqlens_q[batch + 1] - q_start : seqlen_q);
                int s_kv = ((is_varlen != 0) ? cu_seqlens_kv[batch + 1] - cu_seqlens_kv[batch] : seqlen_kv);
                unsigned int q_row = q_tile * 256;
                unsigned int count = 0;
                if ((int)q_row < s_q && s_kv > 0) {
                    if (is_causal != 0) {
                        int q_end = (((int)q_row + 256 < s_q) ? (int)q_row + 256 : s_q);
                        int max_k = q_end + (s_kv - s_q);
                        if (max_k > s_kv) {
                            max_k = s_kv;
                        }
                        count = ((max_k > 0) ? (unsigned int)((max_k + 127) / 128) : 0);
                    } else {
                        count = (unsigned int)((s_kv + 127) / 128);
                    }
                }
                if (count > 0) {
                    mbarrier_wait(epi_empty_addr, _phase_epi_empty_0);
                    _phase_epi_empty_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    __syncwarp();
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (elect_sync()) {
                        mbarrier_arrive(clc_empty_addr);
                    }
                    int causal_off = s_kv - s_q;
                    int my_row = (int)(q_row + stage * 128) + (int)(warp % 4 * 32 + lane);
                    int key_limit = s_kv - 1;
                    int full_key_end = s_kv;
                    if (is_causal != 0) {
                        int r_lim = my_row + causal_off;
                        key_limit = ((r_lim < s_kv - 1) ? r_lim : s_kv - 1);
                        int s_lim = (int)(q_row + stage * 128) + causal_off + 1;
                        full_key_end = ((s_lim < s_kv) ? s_lim : s_kv);
                    }
                    int full_count_i = ((full_key_end > 0) ? full_key_end / 128 : 0);
                    unsigned int full_count = (((unsigned int)full_count_i < count) ? (unsigned int)full_count_i : count);
                    int qbase = (int)bh_q * num_q_blocks;
                    int kbase = (int)bh_kv * num_kv_blocks;
                    int q_blk_idx = (int)(q_row / 128 + stage);
                    int q_blk_safe = ((q_blk_idx < num_q_blocks) ? q_blk_idx : num_q_blocks - 1);
                    float sq = q_scale[qbase + q_blk_safe];
                    float cq = softmax_scale_log2 * sq;
                    float row_max = -CUDART_INF_F;
                    float row_sum = 0.0f;
                    #pragma unroll 1
                    for (unsigned int n_block = 0; n_block < full_count; n_block++) {
                        mbarrier_wait(s_full_addr + (stage) * 8, _phase_s_full);
                        _phase_s_full ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float c_tile = cq * k_scale[kbase + (int)n_block];
                        alignas(8) float sv[128];
                        float tile_max = -CUDART_INF_F;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[0]), "=f"(sv[1]), "=f"(sv[2]), "=f"(sv[3]), "=f"(sv[4]), "=f"(sv[5]), "=f"(sv[6]), "=f"(sv[7]), "=f"(sv[8]), "=f"(sv[9]), "=f"(sv[10]), "=f"(sv[11]), "=f"(sv[12]), "=f"(sv[13]), "=f"(sv[14]), "=f"(sv[15]), "=f"(sv[16]), "=f"(sv[17]), "=f"(sv[18]), "=f"(sv[19]), "=f"(sv[20]), "=f"(sv[21]), "=f"(sv[22]), "=f"(sv[23]), "=f"(sv[24]), "=f"(sv[25]), "=f"(sv[26]), "=f"(sv[27]), "=f"(sv[28]), "=f"(sv[29]), "=f"(sv[30]), "=f"(sv[31])
                            : "r"(s_addr));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[32]), "=f"(sv[33]), "=f"(sv[34]), "=f"(sv[35]), "=f"(sv[36]), "=f"(sv[37]), "=f"(sv[38]), "=f"(sv[39]), "=f"(sv[40]), "=f"(sv[41]), "=f"(sv[42]), "=f"(sv[43]), "=f"(sv[44]), "=f"(sv[45]), "=f"(sv[46]), "=f"(sv[47]), "=f"(sv[48]), "=f"(sv[49]), "=f"(sv[50]), "=f"(sv[51]), "=f"(sv[52]), "=f"(sv[53]), "=f"(sv[54]), "=f"(sv[55]), "=f"(sv[56]), "=f"(sv[57]), "=f"(sv[58]), "=f"(sv[59]), "=f"(sv[60]), "=f"(sv[61]), "=f"(sv[62]), "=f"(sv[63])
                            : "r"(s_addr + 32));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[64]), "=f"(sv[65]), "=f"(sv[66]), "=f"(sv[67]), "=f"(sv[68]), "=f"(sv[69]), "=f"(sv[70]), "=f"(sv[71]), "=f"(sv[72]), "=f"(sv[73]), "=f"(sv[74]), "=f"(sv[75]), "=f"(sv[76]), "=f"(sv[77]), "=f"(sv[78]), "=f"(sv[79]), "=f"(sv[80]), "=f"(sv[81]), "=f"(sv[82]), "=f"(sv[83]), "=f"(sv[84]), "=f"(sv[85]), "=f"(sv[86]), "=f"(sv[87]), "=f"(sv[88]), "=f"(sv[89]), "=f"(sv[90]), "=f"(sv[91]), "=f"(sv[92]), "=f"(sv[93]), "=f"(sv[94]), "=f"(sv[95])
                            : "r"(s_addr + 64));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv[96]), "=f"(sv[97]), "=f"(sv[98]), "=f"(sv[99]), "=f"(sv[100]), "=f"(sv[101]), "=f"(sv[102]), "=f"(sv[103]), "=f"(sv[104]), "=f"(sv[105]), "=f"(sv[106]), "=f"(sv[107]), "=f"(sv[108]), "=f"(sv[109]), "=f"(sv[110]), "=f"(sv[111]), "=f"(sv[112]), "=f"(sv[113]), "=f"(sv[114]), "=f"(sv[115]), "=f"(sv[116]), "=f"(sv[117]), "=f"(sv[118]), "=f"(sv[119]), "=f"(sv[120]), "=f"(sv[121]), "=f"(sv[122]), "=f"(sv[123]), "=f"(sv[124]), "=f"(sv[125]), "=f"(sv[126]), "=f"(sv[127])
                            : "r"(s_addr + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        float2 _reg_reduce_max2_1 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv[0], _reg_reduce_max2_1);
                        row_max_x32_accum(&sv[32], _reg_reduce_max2_1);
                        row_max_x32_accum(&sv[64], _reg_reduce_max2_1);
                        row_max_x32_accum(&sv[96], _reg_reduce_max2_1);
                        float _reg_array_reduce_0 = row_max_reduce(_reg_reduce_max2_1);
                        tile_max = _reg_array_reduce_0;
                        if (stage == 1) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile("barrier.sync 1, 256;" ::: "memory");
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        float scaled_tile = tile_max * c_tile;
                        float chosen = row_max;
                        if (row_max == -CUDART_INF_F) {
                            chosen = scaled_tile;
                        } else if (scaled_tile - row_max > 4.0f) {
                            chosen = scaled_tile;
                        }
                        float bias = ((chosen == -CUDART_INF_F) ? 4.0f : 4.0f - chosen);
                        float log_alpha = ((chosen == -CUDART_INF_F) ? -CUDART_INF_F : row_max - chosen);
                        float _exp2_2 = approx_exp2(log_alpha);
                        float alpha = ((log_alpha >= -4.0f) ? 1.0f : _exp2_2);
                        alignas(8) float alpha_value[1];
                        alpha_value[0] = alpha;
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x1.b32"
                            " [%0], {%1};"
                            :: "r"(s_addr), "f"(alpha_value[0]));
                        int p_addr = s_addr + 64;
                        alignas(8) unsigned int p_lo[16];
                        alignas(8) unsigned int p_hi[16];
                        const float2 _fma_b2_3 = {c_tile, c_tile};
                        const float2 _fma_c2_4 = {bias, bias};
                        float2 _fma_pair_5 = fma_f32x2(make_float2((sv + 0)[0], (sv + 0)[1]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[0] = _fma_pair_5.x;
                        (sv + 0)[1] = _fma_pair_5.y;
                        float2 _fma_pair_6 = fma_f32x2(make_float2((sv + 0)[2], (sv + 0)[3]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[2] = _fma_pair_6.x;
                        (sv + 0)[3] = _fma_pair_6.y;
                        float2 _fma_pair_7 = fma_f32x2(make_float2((sv + 0)[4], (sv + 0)[5]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[4] = _fma_pair_7.x;
                        (sv + 0)[5] = _fma_pair_7.y;
                        float2 _fma_pair_8 = fma_f32x2(make_float2((sv + 0)[6], (sv + 0)[7]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[6] = _fma_pair_8.x;
                        (sv + 0)[7] = _fma_pair_8.y;
                        float2 _fma_pair_9 = fma_f32x2(make_float2((sv + 0)[8], (sv + 0)[9]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[8] = _fma_pair_9.x;
                        (sv + 0)[9] = _fma_pair_9.y;
                        float2 _fma_pair_10 = fma_f32x2(make_float2((sv + 0)[10], (sv + 0)[11]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[10] = _fma_pair_10.x;
                        (sv + 0)[11] = _fma_pair_10.y;
                        float2 _fma_pair_11 = fma_f32x2(make_float2((sv + 0)[12], (sv + 0)[13]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[12] = _fma_pair_11.x;
                        (sv + 0)[13] = _fma_pair_11.y;
                        float2 _fma_pair_12 = fma_f32x2(make_float2((sv + 0)[14], (sv + 0)[15]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[14] = _fma_pair_12.x;
                        (sv + 0)[15] = _fma_pair_12.y;
                        float2 _fma_pair_13 = fma_f32x2(make_float2((sv + 0)[16], (sv + 0)[17]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[16] = _fma_pair_13.x;
                        (sv + 0)[17] = _fma_pair_13.y;
                        float2 _fma_pair_14 = fma_f32x2(make_float2((sv + 0)[18], (sv + 0)[19]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[18] = _fma_pair_14.x;
                        (sv + 0)[19] = _fma_pair_14.y;
                        float2 _fma_pair_15 = fma_f32x2(make_float2((sv + 0)[20], (sv + 0)[21]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[20] = _fma_pair_15.x;
                        (sv + 0)[21] = _fma_pair_15.y;
                        float2 _fma_pair_16 = fma_f32x2(make_float2((sv + 0)[22], (sv + 0)[23]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[22] = _fma_pair_16.x;
                        (sv + 0)[23] = _fma_pair_16.y;
                        float2 _fma_pair_17 = fma_f32x2(make_float2((sv + 0)[24], (sv + 0)[25]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[24] = _fma_pair_17.x;
                        (sv + 0)[25] = _fma_pair_17.y;
                        float2 _fma_pair_18 = fma_f32x2(make_float2((sv + 0)[26], (sv + 0)[27]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[26] = _fma_pair_18.x;
                        (sv + 0)[27] = _fma_pair_18.y;
                        float2 _fma_pair_19 = fma_f32x2(make_float2((sv + 0)[28], (sv + 0)[29]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[28] = _fma_pair_19.x;
                        (sv + 0)[29] = _fma_pair_19.y;
                        float2 _fma_pair_20 = fma_f32x2(make_float2((sv + 0)[30], (sv + 0)[31]), _fma_b2_3, _fma_c2_4);
                        (sv + 0)[30] = _fma_pair_20.x;
                        (sv + 0)[31] = _fma_pair_20.y;
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(scale_full_addr + (stage) * 8);
                        const float2 _fma_b2_21 = {c_tile, c_tile};
                        const float2 _fma_c2_22 = {bias, bias};
                        float2 _fma_pair_23 = fma_f32x2(make_float2((sv + 32)[0], (sv + 32)[1]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[0] = _fma_pair_23.x;
                        (sv + 32)[1] = _fma_pair_23.y;
                        float2 _fma_pair_24 = fma_f32x2(make_float2((sv + 32)[2], (sv + 32)[3]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[2] = _fma_pair_24.x;
                        (sv + 32)[3] = _fma_pair_24.y;
                        float2 _fma_pair_25 = fma_f32x2(make_float2((sv + 32)[4], (sv + 32)[5]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[4] = _fma_pair_25.x;
                        (sv + 32)[5] = _fma_pair_25.y;
                        float2 _fma_pair_26 = fma_f32x2(make_float2((sv + 32)[6], (sv + 32)[7]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[6] = _fma_pair_26.x;
                        (sv + 32)[7] = _fma_pair_26.y;
                        float2 _fma_pair_27 = fma_f32x2(make_float2((sv + 32)[8], (sv + 32)[9]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[8] = _fma_pair_27.x;
                        (sv + 32)[9] = _fma_pair_27.y;
                        float2 _fma_pair_28 = fma_f32x2(make_float2((sv + 32)[10], (sv + 32)[11]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[10] = _fma_pair_28.x;
                        (sv + 32)[11] = _fma_pair_28.y;
                        float2 _fma_pair_29 = fma_f32x2(make_float2((sv + 32)[12], (sv + 32)[13]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[12] = _fma_pair_29.x;
                        (sv + 32)[13] = _fma_pair_29.y;
                        float2 _fma_pair_30 = fma_f32x2(make_float2((sv + 32)[14], (sv + 32)[15]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[14] = _fma_pair_30.x;
                        (sv + 32)[15] = _fma_pair_30.y;
                        float2 _fma_pair_31 = fma_f32x2(make_float2((sv + 32)[16], (sv + 32)[17]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[16] = _fma_pair_31.x;
                        (sv + 32)[17] = _fma_pair_31.y;
                        float2 _fma_pair_32 = fma_f32x2(make_float2((sv + 32)[18], (sv + 32)[19]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[18] = _fma_pair_32.x;
                        (sv + 32)[19] = _fma_pair_32.y;
                        float2 _fma_pair_33 = fma_f32x2(make_float2((sv + 32)[20], (sv + 32)[21]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[20] = _fma_pair_33.x;
                        (sv + 32)[21] = _fma_pair_33.y;
                        float2 _fma_pair_34 = fma_f32x2(make_float2((sv + 32)[22], (sv + 32)[23]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[22] = _fma_pair_34.x;
                        (sv + 32)[23] = _fma_pair_34.y;
                        float2 _fma_pair_35 = fma_f32x2(make_float2((sv + 32)[24], (sv + 32)[25]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[24] = _fma_pair_35.x;
                        (sv + 32)[25] = _fma_pair_35.y;
                        float2 _fma_pair_36 = fma_f32x2(make_float2((sv + 32)[26], (sv + 32)[27]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[26] = _fma_pair_36.x;
                        (sv + 32)[27] = _fma_pair_36.y;
                        float2 _fma_pair_37 = fma_f32x2(make_float2((sv + 32)[28], (sv + 32)[29]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[28] = _fma_pair_37.x;
                        (sv + 32)[29] = _fma_pair_37.y;
                        float2 _fma_pair_38 = fma_f32x2(make_float2((sv + 32)[30], (sv + 32)[31]), _fma_b2_21, _fma_c2_22);
                        (sv + 32)[30] = _fma_pair_38.x;
                        (sv + 32)[31] = _fma_pair_38.y;
                        #pragma unroll
                        for (int _le = 0; _le < 64; _le++) {
                            sv[_le] = approx_exp2(sv[_le]);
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
                                : "=r"(_packed) : "f"(sv[0]), "f"(sv[1]),
                                                   "f"(sv[2]), "f"(sv[3]));
                            p_lo[0] = _packed;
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
                            p_lo[1] = _packed;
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
                            p_lo[2] = _packed;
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
                            p_lo[3] = _packed;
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
                            p_lo[4] = _packed;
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
                            p_lo[5] = _packed;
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
                            p_lo[6] = _packed;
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
                            p_lo[7] = _packed;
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
                                : "=r"(_packed) : "f"(sv[32]), "f"(sv[33]),
                                                   "f"(sv[34]), "f"(sv[35]));
                            p_lo[8] = _packed;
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
                                : "=r"(_packed) : "f"(sv[36]), "f"(sv[37]),
                                                   "f"(sv[38]), "f"(sv[39]));
                            p_lo[9] = _packed;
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
                                : "=r"(_packed) : "f"(sv[40]), "f"(sv[41]),
                                                   "f"(sv[42]), "f"(sv[43]));
                            p_lo[10] = _packed;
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
                                : "=r"(_packed) : "f"(sv[44]), "f"(sv[45]),
                                                   "f"(sv[46]), "f"(sv[47]));
                            p_lo[11] = _packed;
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
                                : "=r"(_packed) : "f"(sv[48]), "f"(sv[49]),
                                                   "f"(sv[50]), "f"(sv[51]));
                            p_lo[12] = _packed;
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
                                : "=r"(_packed) : "f"(sv[52]), "f"(sv[53]),
                                                   "f"(sv[54]), "f"(sv[55]));
                            p_lo[13] = _packed;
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
                                : "=r"(_packed) : "f"(sv[56]), "f"(sv[57]),
                                                   "f"(sv[58]), "f"(sv[59]));
                            p_lo[14] = _packed;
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
                                : "=r"(_packed) : "f"(sv[60]), "f"(sv[61]),
                                                   "f"(sv[62]), "f"(sv[63]));
                            p_lo[15] = _packed;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_addr), "r"(p_lo[0]), "r"(p_lo[1]), "r"(p_lo[2]), "r"(p_lo[3]), "r"(p_lo[4]), "r"(p_lo[5]), "r"(p_lo[6]), "r"(p_lo[7]), "r"(p_lo[8]), "r"(p_lo[9]), "r"(p_lo[10]), "r"(p_lo[11]), "r"(p_lo[12]), "r"(p_lo[13]), "r"(p_lo[14]), "r"(p_lo[15]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(p_full_addr + (stage) * 8);
                        const float2 _fma_b2_39 = {c_tile, c_tile};
                        const float2 _fma_c2_40 = {bias, bias};
                        #pragma unroll
                        for (int _lf = 0; _lf < 32; _lf++)
                            fma_f32x2_inplace(&reinterpret_cast<float2*>((sv + 64))[_lf], _fma_b2_39, _fma_c2_40);
                        #pragma unroll
                        for (int _le = 0; _le < 64; _le++) {
                            sv[_le + 64] = approx_exp2(sv[_le + 64]);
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
                                : "=r"(_packed) : "f"(sv[64]), "f"(sv[65]),
                                                   "f"(sv[66]), "f"(sv[67]));
                            p_hi[0] = _packed;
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
                                : "=r"(_packed) : "f"(sv[68]), "f"(sv[69]),
                                                   "f"(sv[70]), "f"(sv[71]));
                            p_hi[1] = _packed;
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
                                : "=r"(_packed) : "f"(sv[72]), "f"(sv[73]),
                                                   "f"(sv[74]), "f"(sv[75]));
                            p_hi[2] = _packed;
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
                                : "=r"(_packed) : "f"(sv[76]), "f"(sv[77]),
                                                   "f"(sv[78]), "f"(sv[79]));
                            p_hi[3] = _packed;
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
                                : "=r"(_packed) : "f"(sv[80]), "f"(sv[81]),
                                                   "f"(sv[82]), "f"(sv[83]));
                            p_hi[4] = _packed;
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
                                : "=r"(_packed) : "f"(sv[84]), "f"(sv[85]),
                                                   "f"(sv[86]), "f"(sv[87]));
                            p_hi[5] = _packed;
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
                                : "=r"(_packed) : "f"(sv[88]), "f"(sv[89]),
                                                   "f"(sv[90]), "f"(sv[91]));
                            p_hi[6] = _packed;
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
                                : "=r"(_packed) : "f"(sv[92]), "f"(sv[93]),
                                                   "f"(sv[94]), "f"(sv[95]));
                            p_hi[7] = _packed;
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
                                : "=r"(_packed) : "f"(sv[96]), "f"(sv[97]),
                                                   "f"(sv[98]), "f"(sv[99]));
                            p_hi[8] = _packed;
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
                                : "=r"(_packed) : "f"(sv[100]), "f"(sv[101]),
                                                   "f"(sv[102]), "f"(sv[103]));
                            p_hi[9] = _packed;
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
                                : "=r"(_packed) : "f"(sv[104]), "f"(sv[105]),
                                                   "f"(sv[106]), "f"(sv[107]));
                            p_hi[10] = _packed;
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
                                : "=r"(_packed) : "f"(sv[108]), "f"(sv[109]),
                                                   "f"(sv[110]), "f"(sv[111]));
                            p_hi[11] = _packed;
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
                                : "=r"(_packed) : "f"(sv[112]), "f"(sv[113]),
                                                   "f"(sv[114]), "f"(sv[115]));
                            p_hi[12] = _packed;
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
                                : "=r"(_packed) : "f"(sv[116]), "f"(sv[117]),
                                                   "f"(sv[118]), "f"(sv[119]));
                            p_hi[13] = _packed;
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
                                : "=r"(_packed) : "f"(sv[120]), "f"(sv[121]),
                                                   "f"(sv[122]), "f"(sv[123]));
                            p_hi[14] = _packed;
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
                                : "=r"(_packed) : "f"(sv[124]), "f"(sv[125]),
                                                   "f"(sv[126]), "f"(sv[127]));
                            p_hi[15] = _packed;
                        }
                        if (stage == 0) {
                            asm volatile("barrier.sync 1, 256;" ::: "memory");
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_addr + 16), "r"(p_hi[0]), "r"(p_hi[1]), "r"(p_hi[2]), "r"(p_hi[3]), "r"(p_hi[4]), "r"(p_hi[5]), "r"(p_hi[6]), "r"(p_hi[7]), "r"(p_hi[8]), "r"(p_hi[9]), "r"(p_hi[10]), "r"(p_hi[11]), "r"(p_hi[12]), "r"(p_hi[13]), "r"(p_hi[14]), "r"(p_hi[15]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(p_full_2_addr + (stage) * 8);
                        float2 partial = make_float2(sv[0], sv[1]);
                        #pragma unroll
                        for (int pair = 2; pair < 32; pair += 2) {
                            partial = add_f32x2(partial, make_float2(sv[pair], sv[pair + 1]));
                        }
                        float2 sum0 = partial;
                        float2 partial_0 = make_float2(sv[32], sv[33]);
                        #pragma unroll
                        for (int pair_1 = 34; pair_1 < 64; pair_1 += 2) {
                            partial_0 = add_f32x2(partial_0, make_float2(sv[pair_1], sv[pair_1 + 1]));
                        }
                        float2 sum1 = partial_0;
                        float2 partial_1 = make_float2(sv[64], sv[65]);
                        #pragma unroll
                        for (int pair_2 = 66; pair_2 < 96; pair_2 += 2) {
                            partial_1 = add_f32x2(partial_1, make_float2(sv[pair_2], sv[pair_2 + 1]));
                        }
                        float2 sum2 = partial_1;
                        float2 partial_2 = make_float2(sv[96], sv[97]);
                        #pragma unroll
                        for (int pair_3 = 98; pair_3 < 128; pair_3 += 2) {
                            partial_2 = add_f32x2(partial_2, make_float2(sv[pair_3], sv[pair_3 + 1]));
                        }
                        float2 sum3 = partial_2;
                        float2 total = add_f32x2(add_f32x2(sum0, sum1), add_f32x2(sum2, sum3));
                        float new_sum = __fmaf_rn(row_sum, alpha, total.x) + total.y;
                        row_max = chosen;
                        row_sum = new_sum;
                    }
                    #pragma unroll 1
                    for (unsigned int n_block_1 = full_count; n_block_1 < count; n_block_1++) {
                        mbarrier_wait(s_full_addr + (stage) * 8, _phase_s_full);
                        _phase_s_full ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        float c_tile_1 = cq * k_scale[kbase + (int)n_block_1];
                        alignas(8) float sv_1[128];
                        float tile_max_1 = -CUDART_INF_F;
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv_1[0]), "=f"(sv_1[1]), "=f"(sv_1[2]), "=f"(sv_1[3]), "=f"(sv_1[4]), "=f"(sv_1[5]), "=f"(sv_1[6]), "=f"(sv_1[7]), "=f"(sv_1[8]), "=f"(sv_1[9]), "=f"(sv_1[10]), "=f"(sv_1[11]), "=f"(sv_1[12]), "=f"(sv_1[13]), "=f"(sv_1[14]), "=f"(sv_1[15]), "=f"(sv_1[16]), "=f"(sv_1[17]), "=f"(sv_1[18]), "=f"(sv_1[19]), "=f"(sv_1[20]), "=f"(sv_1[21]), "=f"(sv_1[22]), "=f"(sv_1[23]), "=f"(sv_1[24]), "=f"(sv_1[25]), "=f"(sv_1[26]), "=f"(sv_1[27]), "=f"(sv_1[28]), "=f"(sv_1[29]), "=f"(sv_1[30]), "=f"(sv_1[31])
                            : "r"(s_addr));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv_1[32]), "=f"(sv_1[33]), "=f"(sv_1[34]), "=f"(sv_1[35]), "=f"(sv_1[36]), "=f"(sv_1[37]), "=f"(sv_1[38]), "=f"(sv_1[39]), "=f"(sv_1[40]), "=f"(sv_1[41]), "=f"(sv_1[42]), "=f"(sv_1[43]), "=f"(sv_1[44]), "=f"(sv_1[45]), "=f"(sv_1[46]), "=f"(sv_1[47]), "=f"(sv_1[48]), "=f"(sv_1[49]), "=f"(sv_1[50]), "=f"(sv_1[51]), "=f"(sv_1[52]), "=f"(sv_1[53]), "=f"(sv_1[54]), "=f"(sv_1[55]), "=f"(sv_1[56]), "=f"(sv_1[57]), "=f"(sv_1[58]), "=f"(sv_1[59]), "=f"(sv_1[60]), "=f"(sv_1[61]), "=f"(sv_1[62]), "=f"(sv_1[63])
                            : "r"(s_addr + 32));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv_1[64]), "=f"(sv_1[65]), "=f"(sv_1[66]), "=f"(sv_1[67]), "=f"(sv_1[68]), "=f"(sv_1[69]), "=f"(sv_1[70]), "=f"(sv_1[71]), "=f"(sv_1[72]), "=f"(sv_1[73]), "=f"(sv_1[74]), "=f"(sv_1[75]), "=f"(sv_1[76]), "=f"(sv_1[77]), "=f"(sv_1[78]), "=f"(sv_1[79]), "=f"(sv_1[80]), "=f"(sv_1[81]), "=f"(sv_1[82]), "=f"(sv_1[83]), "=f"(sv_1[84]), "=f"(sv_1[85]), "=f"(sv_1[86]), "=f"(sv_1[87]), "=f"(sv_1[88]), "=f"(sv_1[89]), "=f"(sv_1[90]), "=f"(sv_1[91]), "=f"(sv_1[92]), "=f"(sv_1[93]), "=f"(sv_1[94]), "=f"(sv_1[95])
                            : "r"(s_addr + 64));
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(sv_1[96]), "=f"(sv_1[97]), "=f"(sv_1[98]), "=f"(sv_1[99]), "=f"(sv_1[100]), "=f"(sv_1[101]), "=f"(sv_1[102]), "=f"(sv_1[103]), "=f"(sv_1[104]), "=f"(sv_1[105]), "=f"(sv_1[106]), "=f"(sv_1[107]), "=f"(sv_1[108]), "=f"(sv_1[109]), "=f"(sv_1[110]), "=f"(sv_1[111]), "=f"(sv_1[112]), "=f"(sv_1[113]), "=f"(sv_1[114]), "=f"(sv_1[115]), "=f"(sv_1[116]), "=f"(sv_1[117]), "=f"(sv_1[118]), "=f"(sv_1[119]), "=f"(sv_1[120]), "=f"(sv_1[121]), "=f"(sv_1[122]), "=f"(sv_1[123]), "=f"(sv_1[124]), "=f"(sv_1[125]), "=f"(sv_1[126]), "=f"(sv_1[127])
                            : "r"(s_addr + 96));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int valid_count = key_limit - (int)(n_block_1 * 128) + 1;
                        uint32_t _thresh_mask_41;
                        {
                            int _lim_42 = valid_count;
                            if (_lim_42 <= 0) { _thresh_mask_41 = 0u; }
                            else if (_lim_42 >= 32) { _thresh_mask_41 = 0xFFFFFFFFu; }
                            else {
                                asm volatile("{"
                                    ".reg .u32 t;\n\t"
                                    "shl.b32 t, 1, %1;\n\t"
                                    "add.u32 %0, t, -1;\n\t"
                                    "}" : "=r"(_thresh_mask_41) : "r"(_lim_42));
                            }
                        }
                        if (!(_thresh_mask_41 & (1u << 0))) sv_1[0] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 1))) sv_1[1] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 2))) sv_1[2] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 3))) sv_1[3] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 4))) sv_1[4] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 5))) sv_1[5] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 6))) sv_1[6] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 7))) sv_1[7] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 8))) sv_1[8] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 9))) sv_1[9] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 10))) sv_1[10] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 11))) sv_1[11] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 12))) sv_1[12] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 13))) sv_1[13] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 14))) sv_1[14] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 15))) sv_1[15] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 16))) sv_1[16] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 17))) sv_1[17] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 18))) sv_1[18] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 19))) sv_1[19] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 20))) sv_1[20] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 21))) sv_1[21] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 22))) sv_1[22] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 23))) sv_1[23] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 24))) sv_1[24] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 25))) sv_1[25] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 26))) sv_1[26] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 27))) sv_1[27] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 28))) sv_1[28] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 29))) sv_1[29] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 30))) sv_1[30] = -CUDART_INF_F;
                        if (!(_thresh_mask_41 & (1u << 31))) sv_1[31] = -CUDART_INF_F;
                        uint32_t _thresh_mask_43;
                        {
                            int _lim_44 = valid_count - 32;
                            if (_lim_44 <= 0) { _thresh_mask_43 = 0u; }
                            else if (_lim_44 >= 32) { _thresh_mask_43 = 0xFFFFFFFFu; }
                            else {
                                asm volatile("{"
                                    ".reg .u32 t;\n\t"
                                    "shl.b32 t, 1, %1;\n\t"
                                    "add.u32 %0, t, -1;\n\t"
                                    "}" : "=r"(_thresh_mask_43) : "r"(_lim_44));
                            }
                        }
                        if (!(_thresh_mask_43 & (1u << 0))) sv_1[32] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 1))) sv_1[33] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 2))) sv_1[34] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 3))) sv_1[35] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 4))) sv_1[36] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 5))) sv_1[37] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 6))) sv_1[38] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 7))) sv_1[39] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 8))) sv_1[40] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 9))) sv_1[41] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 10))) sv_1[42] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 11))) sv_1[43] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 12))) sv_1[44] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 13))) sv_1[45] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 14))) sv_1[46] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 15))) sv_1[47] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 16))) sv_1[48] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 17))) sv_1[49] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 18))) sv_1[50] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 19))) sv_1[51] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 20))) sv_1[52] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 21))) sv_1[53] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 22))) sv_1[54] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 23))) sv_1[55] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 24))) sv_1[56] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 25))) sv_1[57] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 26))) sv_1[58] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 27))) sv_1[59] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 28))) sv_1[60] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 29))) sv_1[61] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 30))) sv_1[62] = -CUDART_INF_F;
                        if (!(_thresh_mask_43 & (1u << 31))) sv_1[63] = -CUDART_INF_F;
                        uint32_t _thresh_mask_45;
                        {
                            int _lim_46 = valid_count - 64;
                            if (_lim_46 <= 0) { _thresh_mask_45 = 0u; }
                            else if (_lim_46 >= 32) { _thresh_mask_45 = 0xFFFFFFFFu; }
                            else {
                                asm volatile("{"
                                    ".reg .u32 t;\n\t"
                                    "shl.b32 t, 1, %1;\n\t"
                                    "add.u32 %0, t, -1;\n\t"
                                    "}" : "=r"(_thresh_mask_45) : "r"(_lim_46));
                            }
                        }
                        if (!(_thresh_mask_45 & (1u << 0))) sv_1[64] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 1))) sv_1[65] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 2))) sv_1[66] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 3))) sv_1[67] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 4))) sv_1[68] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 5))) sv_1[69] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 6))) sv_1[70] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 7))) sv_1[71] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 8))) sv_1[72] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 9))) sv_1[73] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 10))) sv_1[74] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 11))) sv_1[75] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 12))) sv_1[76] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 13))) sv_1[77] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 14))) sv_1[78] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 15))) sv_1[79] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 16))) sv_1[80] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 17))) sv_1[81] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 18))) sv_1[82] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 19))) sv_1[83] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 20))) sv_1[84] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 21))) sv_1[85] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 22))) sv_1[86] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 23))) sv_1[87] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 24))) sv_1[88] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 25))) sv_1[89] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 26))) sv_1[90] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 27))) sv_1[91] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 28))) sv_1[92] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 29))) sv_1[93] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 30))) sv_1[94] = -CUDART_INF_F;
                        if (!(_thresh_mask_45 & (1u << 31))) sv_1[95] = -CUDART_INF_F;
                        uint32_t _thresh_mask_47;
                        {
                            int _lim_48 = valid_count - 96;
                            if (_lim_48 <= 0) { _thresh_mask_47 = 0u; }
                            else if (_lim_48 >= 32) { _thresh_mask_47 = 0xFFFFFFFFu; }
                            else {
                                asm volatile("{"
                                    ".reg .u32 t;\n\t"
                                    "shl.b32 t, 1, %1;\n\t"
                                    "add.u32 %0, t, -1;\n\t"
                                    "}" : "=r"(_thresh_mask_47) : "r"(_lim_48));
                            }
                        }
                        if (!(_thresh_mask_47 & (1u << 0))) sv_1[96] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 1))) sv_1[97] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 2))) sv_1[98] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 3))) sv_1[99] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 4))) sv_1[100] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 5))) sv_1[101] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 6))) sv_1[102] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 7))) sv_1[103] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 8))) sv_1[104] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 9))) sv_1[105] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 10))) sv_1[106] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 11))) sv_1[107] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 12))) sv_1[108] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 13))) sv_1[109] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 14))) sv_1[110] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 15))) sv_1[111] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 16))) sv_1[112] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 17))) sv_1[113] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 18))) sv_1[114] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 19))) sv_1[115] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 20))) sv_1[116] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 21))) sv_1[117] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 22))) sv_1[118] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 23))) sv_1[119] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 24))) sv_1[120] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 25))) sv_1[121] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 26))) sv_1[122] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 27))) sv_1[123] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 28))) sv_1[124] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 29))) sv_1[125] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 30))) sv_1[126] = -CUDART_INF_F;
                        if (!(_thresh_mask_47 & (1u << 31))) sv_1[127] = -CUDART_INF_F;
                        float2 _reg_reduce_max2_50 = {-CUDART_INF_F, -CUDART_INF_F};
                        row_max_x32_accum(&sv_1[0], _reg_reduce_max2_50);
                        row_max_x32_accum(&sv_1[32], _reg_reduce_max2_50);
                        row_max_x32_accum(&sv_1[64], _reg_reduce_max2_50);
                        row_max_x32_accum(&sv_1[96], _reg_reduce_max2_50);
                        float _reg_array_reduce_49 = row_max_reduce(_reg_reduce_max2_50);
                        tile_max_1 = _reg_array_reduce_49;
                        if (stage == 1) {
                            asm volatile("tcgen05.fence::before_thread_sync;");
                            asm volatile("barrier.sync 1, 256;" ::: "memory");
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        float scaled_tile_1 = tile_max_1 * c_tile_1;
                        float chosen_1 = row_max;
                        if (row_max == -CUDART_INF_F) {
                            chosen_1 = scaled_tile_1;
                        } else if (scaled_tile_1 - row_max > 4.0f) {
                            chosen_1 = scaled_tile_1;
                        }
                        float bias_1 = ((chosen_1 == -CUDART_INF_F) ? 4.0f : 4.0f - chosen_1);
                        float log_alpha_1 = ((chosen_1 == -CUDART_INF_F) ? -CUDART_INF_F : row_max - chosen_1);
                        float _exp2_51 = approx_exp2(log_alpha_1);
                        float alpha_1 = ((log_alpha_1 >= -4.0f) ? 1.0f : _exp2_51);
                        alignas(8) float alpha_value_1[1];
                        alpha_value_1[0] = alpha_1;
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x1.b32"
                            " [%0], {%1};"
                            :: "r"(s_addr), "f"(alpha_value_1[0]));
                        int p_addr_1 = s_addr + 64;
                        alignas(8) unsigned int p_lo_1[16];
                        alignas(8) unsigned int p_hi_1[16];
                        const float2 _fma_b2_52 = {c_tile_1, c_tile_1};
                        const float2 _fma_c2_53 = {bias_1, bias_1};
                        float2 _fma_pair_54 = fma_f32x2(make_float2((sv_1 + 0)[0], (sv_1 + 0)[1]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[0] = _fma_pair_54.x;
                        (sv_1 + 0)[1] = _fma_pair_54.y;
                        float2 _fma_pair_55 = fma_f32x2(make_float2((sv_1 + 0)[2], (sv_1 + 0)[3]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[2] = _fma_pair_55.x;
                        (sv_1 + 0)[3] = _fma_pair_55.y;
                        float2 _fma_pair_56 = fma_f32x2(make_float2((sv_1 + 0)[4], (sv_1 + 0)[5]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[4] = _fma_pair_56.x;
                        (sv_1 + 0)[5] = _fma_pair_56.y;
                        float2 _fma_pair_57 = fma_f32x2(make_float2((sv_1 + 0)[6], (sv_1 + 0)[7]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[6] = _fma_pair_57.x;
                        (sv_1 + 0)[7] = _fma_pair_57.y;
                        float2 _fma_pair_58 = fma_f32x2(make_float2((sv_1 + 0)[8], (sv_1 + 0)[9]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[8] = _fma_pair_58.x;
                        (sv_1 + 0)[9] = _fma_pair_58.y;
                        float2 _fma_pair_59 = fma_f32x2(make_float2((sv_1 + 0)[10], (sv_1 + 0)[11]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[10] = _fma_pair_59.x;
                        (sv_1 + 0)[11] = _fma_pair_59.y;
                        float2 _fma_pair_60 = fma_f32x2(make_float2((sv_1 + 0)[12], (sv_1 + 0)[13]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[12] = _fma_pair_60.x;
                        (sv_1 + 0)[13] = _fma_pair_60.y;
                        float2 _fma_pair_61 = fma_f32x2(make_float2((sv_1 + 0)[14], (sv_1 + 0)[15]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[14] = _fma_pair_61.x;
                        (sv_1 + 0)[15] = _fma_pair_61.y;
                        float2 _fma_pair_62 = fma_f32x2(make_float2((sv_1 + 0)[16], (sv_1 + 0)[17]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[16] = _fma_pair_62.x;
                        (sv_1 + 0)[17] = _fma_pair_62.y;
                        float2 _fma_pair_63 = fma_f32x2(make_float2((sv_1 + 0)[18], (sv_1 + 0)[19]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[18] = _fma_pair_63.x;
                        (sv_1 + 0)[19] = _fma_pair_63.y;
                        float2 _fma_pair_64 = fma_f32x2(make_float2((sv_1 + 0)[20], (sv_1 + 0)[21]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[20] = _fma_pair_64.x;
                        (sv_1 + 0)[21] = _fma_pair_64.y;
                        float2 _fma_pair_65 = fma_f32x2(make_float2((sv_1 + 0)[22], (sv_1 + 0)[23]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[22] = _fma_pair_65.x;
                        (sv_1 + 0)[23] = _fma_pair_65.y;
                        float2 _fma_pair_66 = fma_f32x2(make_float2((sv_1 + 0)[24], (sv_1 + 0)[25]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[24] = _fma_pair_66.x;
                        (sv_1 + 0)[25] = _fma_pair_66.y;
                        float2 _fma_pair_67 = fma_f32x2(make_float2((sv_1 + 0)[26], (sv_1 + 0)[27]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[26] = _fma_pair_67.x;
                        (sv_1 + 0)[27] = _fma_pair_67.y;
                        float2 _fma_pair_68 = fma_f32x2(make_float2((sv_1 + 0)[28], (sv_1 + 0)[29]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[28] = _fma_pair_68.x;
                        (sv_1 + 0)[29] = _fma_pair_68.y;
                        float2 _fma_pair_69 = fma_f32x2(make_float2((sv_1 + 0)[30], (sv_1 + 0)[31]), _fma_b2_52, _fma_c2_53);
                        (sv_1 + 0)[30] = _fma_pair_69.x;
                        (sv_1 + 0)[31] = _fma_pair_69.y;
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(scale_full_addr + (stage) * 8);
                        const float2 _fma_b2_70 = {c_tile_1, c_tile_1};
                        const float2 _fma_c2_71 = {bias_1, bias_1};
                        float2 _fma_pair_72 = fma_f32x2(make_float2((sv_1 + 32)[0], (sv_1 + 32)[1]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[0] = _fma_pair_72.x;
                        (sv_1 + 32)[1] = _fma_pair_72.y;
                        float2 _fma_pair_73 = fma_f32x2(make_float2((sv_1 + 32)[2], (sv_1 + 32)[3]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[2] = _fma_pair_73.x;
                        (sv_1 + 32)[3] = _fma_pair_73.y;
                        float2 _fma_pair_74 = fma_f32x2(make_float2((sv_1 + 32)[4], (sv_1 + 32)[5]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[4] = _fma_pair_74.x;
                        (sv_1 + 32)[5] = _fma_pair_74.y;
                        float2 _fma_pair_75 = fma_f32x2(make_float2((sv_1 + 32)[6], (sv_1 + 32)[7]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[6] = _fma_pair_75.x;
                        (sv_1 + 32)[7] = _fma_pair_75.y;
                        float2 _fma_pair_76 = fma_f32x2(make_float2((sv_1 + 32)[8], (sv_1 + 32)[9]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[8] = _fma_pair_76.x;
                        (sv_1 + 32)[9] = _fma_pair_76.y;
                        float2 _fma_pair_77 = fma_f32x2(make_float2((sv_1 + 32)[10], (sv_1 + 32)[11]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[10] = _fma_pair_77.x;
                        (sv_1 + 32)[11] = _fma_pair_77.y;
                        float2 _fma_pair_78 = fma_f32x2(make_float2((sv_1 + 32)[12], (sv_1 + 32)[13]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[12] = _fma_pair_78.x;
                        (sv_1 + 32)[13] = _fma_pair_78.y;
                        float2 _fma_pair_79 = fma_f32x2(make_float2((sv_1 + 32)[14], (sv_1 + 32)[15]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[14] = _fma_pair_79.x;
                        (sv_1 + 32)[15] = _fma_pair_79.y;
                        float2 _fma_pair_80 = fma_f32x2(make_float2((sv_1 + 32)[16], (sv_1 + 32)[17]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[16] = _fma_pair_80.x;
                        (sv_1 + 32)[17] = _fma_pair_80.y;
                        float2 _fma_pair_81 = fma_f32x2(make_float2((sv_1 + 32)[18], (sv_1 + 32)[19]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[18] = _fma_pair_81.x;
                        (sv_1 + 32)[19] = _fma_pair_81.y;
                        float2 _fma_pair_82 = fma_f32x2(make_float2((sv_1 + 32)[20], (sv_1 + 32)[21]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[20] = _fma_pair_82.x;
                        (sv_1 + 32)[21] = _fma_pair_82.y;
                        float2 _fma_pair_83 = fma_f32x2(make_float2((sv_1 + 32)[22], (sv_1 + 32)[23]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[22] = _fma_pair_83.x;
                        (sv_1 + 32)[23] = _fma_pair_83.y;
                        float2 _fma_pair_84 = fma_f32x2(make_float2((sv_1 + 32)[24], (sv_1 + 32)[25]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[24] = _fma_pair_84.x;
                        (sv_1 + 32)[25] = _fma_pair_84.y;
                        float2 _fma_pair_85 = fma_f32x2(make_float2((sv_1 + 32)[26], (sv_1 + 32)[27]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[26] = _fma_pair_85.x;
                        (sv_1 + 32)[27] = _fma_pair_85.y;
                        float2 _fma_pair_86 = fma_f32x2(make_float2((sv_1 + 32)[28], (sv_1 + 32)[29]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[28] = _fma_pair_86.x;
                        (sv_1 + 32)[29] = _fma_pair_86.y;
                        float2 _fma_pair_87 = fma_f32x2(make_float2((sv_1 + 32)[30], (sv_1 + 32)[31]), _fma_b2_70, _fma_c2_71);
                        (sv_1 + 32)[30] = _fma_pair_87.x;
                        (sv_1 + 32)[31] = _fma_pair_87.y;
                        #pragma unroll
                        for (int _le = 0; _le < 64; _le++) {
                            sv_1[_le] = approx_exp2(sv_1[_le]);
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
                                : "=r"(_packed) : "f"(sv_1[0]), "f"(sv_1[1]),
                                                   "f"(sv_1[2]), "f"(sv_1[3]));
                            p_lo_1[0] = _packed;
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
                            p_lo_1[1] = _packed;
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
                            p_lo_1[2] = _packed;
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
                            p_lo_1[3] = _packed;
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
                            p_lo_1[4] = _packed;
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
                            p_lo_1[5] = _packed;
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
                            p_lo_1[6] = _packed;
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
                            p_lo_1[7] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[32]), "f"(sv_1[33]),
                                                   "f"(sv_1[34]), "f"(sv_1[35]));
                            p_lo_1[8] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[36]), "f"(sv_1[37]),
                                                   "f"(sv_1[38]), "f"(sv_1[39]));
                            p_lo_1[9] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[40]), "f"(sv_1[41]),
                                                   "f"(sv_1[42]), "f"(sv_1[43]));
                            p_lo_1[10] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[44]), "f"(sv_1[45]),
                                                   "f"(sv_1[46]), "f"(sv_1[47]));
                            p_lo_1[11] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[48]), "f"(sv_1[49]),
                                                   "f"(sv_1[50]), "f"(sv_1[51]));
                            p_lo_1[12] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[52]), "f"(sv_1[53]),
                                                   "f"(sv_1[54]), "f"(sv_1[55]));
                            p_lo_1[13] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[56]), "f"(sv_1[57]),
                                                   "f"(sv_1[58]), "f"(sv_1[59]));
                            p_lo_1[14] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[60]), "f"(sv_1[61]),
                                                   "f"(sv_1[62]), "f"(sv_1[63]));
                            p_lo_1[15] = _packed;
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_addr_1), "r"(p_lo_1[0]), "r"(p_lo_1[1]), "r"(p_lo_1[2]), "r"(p_lo_1[3]), "r"(p_lo_1[4]), "r"(p_lo_1[5]), "r"(p_lo_1[6]), "r"(p_lo_1[7]), "r"(p_lo_1[8]), "r"(p_lo_1[9]), "r"(p_lo_1[10]), "r"(p_lo_1[11]), "r"(p_lo_1[12]), "r"(p_lo_1[13]), "r"(p_lo_1[14]), "r"(p_lo_1[15]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(p_full_addr + (stage) * 8);
                        const float2 _fma_b2_88 = {c_tile_1, c_tile_1};
                        const float2 _fma_c2_89 = {bias_1, bias_1};
                        #pragma unroll
                        for (int _lf = 0; _lf < 32; _lf++)
                            fma_f32x2_inplace(&reinterpret_cast<float2*>((sv_1 + 64))[_lf], _fma_b2_88, _fma_c2_89);
                        #pragma unroll
                        for (int _le = 0; _le < 64; _le++) {
                            sv_1[_le + 64] = approx_exp2(sv_1[_le + 64]);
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
                                : "=r"(_packed) : "f"(sv_1[64]), "f"(sv_1[65]),
                                                   "f"(sv_1[66]), "f"(sv_1[67]));
                            p_hi_1[0] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[68]), "f"(sv_1[69]),
                                                   "f"(sv_1[70]), "f"(sv_1[71]));
                            p_hi_1[1] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[72]), "f"(sv_1[73]),
                                                   "f"(sv_1[74]), "f"(sv_1[75]));
                            p_hi_1[2] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[76]), "f"(sv_1[77]),
                                                   "f"(sv_1[78]), "f"(sv_1[79]));
                            p_hi_1[3] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[80]), "f"(sv_1[81]),
                                                   "f"(sv_1[82]), "f"(sv_1[83]));
                            p_hi_1[4] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[84]), "f"(sv_1[85]),
                                                   "f"(sv_1[86]), "f"(sv_1[87]));
                            p_hi_1[5] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[88]), "f"(sv_1[89]),
                                                   "f"(sv_1[90]), "f"(sv_1[91]));
                            p_hi_1[6] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[92]), "f"(sv_1[93]),
                                                   "f"(sv_1[94]), "f"(sv_1[95]));
                            p_hi_1[7] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[96]), "f"(sv_1[97]),
                                                   "f"(sv_1[98]), "f"(sv_1[99]));
                            p_hi_1[8] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[100]), "f"(sv_1[101]),
                                                   "f"(sv_1[102]), "f"(sv_1[103]));
                            p_hi_1[9] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[104]), "f"(sv_1[105]),
                                                   "f"(sv_1[106]), "f"(sv_1[107]));
                            p_hi_1[10] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[108]), "f"(sv_1[109]),
                                                   "f"(sv_1[110]), "f"(sv_1[111]));
                            p_hi_1[11] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[112]), "f"(sv_1[113]),
                                                   "f"(sv_1[114]), "f"(sv_1[115]));
                            p_hi_1[12] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[116]), "f"(sv_1[117]),
                                                   "f"(sv_1[118]), "f"(sv_1[119]));
                            p_hi_1[13] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[120]), "f"(sv_1[121]),
                                                   "f"(sv_1[122]), "f"(sv_1[123]));
                            p_hi_1[14] = _packed;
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
                                : "=r"(_packed) : "f"(sv_1[124]), "f"(sv_1[125]),
                                                   "f"(sv_1[126]), "f"(sv_1[127]));
                            p_hi_1[15] = _packed;
                        }
                        if (stage == 0) {
                            asm volatile("barrier.sync 1, 256;" ::: "memory");
                            asm volatile("tcgen05.fence::after_thread_sync;");
                        }
                        asm volatile(
                            "tcgen05.st.sync.aligned.32x32b.x16.b32"
                            " [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
                            :: "r"(p_addr_1 + 16), "r"(p_hi_1[0]), "r"(p_hi_1[1]), "r"(p_hi_1[2]), "r"(p_hi_1[3]), "r"(p_hi_1[4]), "r"(p_hi_1[5]), "r"(p_hi_1[6]), "r"(p_hi_1[7]), "r"(p_hi_1[8]), "r"(p_hi_1[9]), "r"(p_hi_1[10]), "r"(p_hi_1[11]), "r"(p_hi_1[12]), "r"(p_hi_1[13]), "r"(p_hi_1[14]), "r"(p_hi_1[15]));
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(p_full_2_addr + (stage) * 8);
                        float2 partial_3 = make_float2(sv_1[0], sv_1[1]);
                        #pragma unroll
                        for (int pair_4 = 2; pair_4 < 32; pair_4 += 2) {
                            partial_3 = add_f32x2(partial_3, make_float2(sv_1[pair_4], sv_1[pair_4 + 1]));
                        }
                        float2 sum0_1 = partial_3;
                        float2 partial_3_1 = make_float2(sv_1[32], sv_1[33]);
                        #pragma unroll
                        for (int pair_5 = 34; pair_5 < 64; pair_5 += 2) {
                            partial_3_1 = add_f32x2(partial_3_1, make_float2(sv_1[pair_5], sv_1[pair_5 + 1]));
                        }
                        float2 sum1_1 = partial_3_1;
                        float2 partial_4 = make_float2(sv_1[64], sv_1[65]);
                        #pragma unroll
                        for (int pair_6 = 66; pair_6 < 96; pair_6 += 2) {
                            partial_4 = add_f32x2(partial_4, make_float2(sv_1[pair_6], sv_1[pair_6 + 1]));
                        }
                        float2 sum2_1 = partial_4;
                        float2 partial_5 = make_float2(sv_1[96], sv_1[97]);
                        #pragma unroll
                        for (int pair_7 = 98; pair_7 < 128; pair_7 += 2) {
                            partial_5 = add_f32x2(partial_5, make_float2(sv_1[pair_7], sv_1[pair_7 + 1]));
                        }
                        float2 sum3_1 = partial_5;
                        float2 total_1 = add_f32x2(add_f32x2(sum0_1, sum1_1), add_f32x2(sum2_1, sum3_1));
                        float new_sum_1 = __fmaf_rn(row_sum, alpha_1, total_1.x) + total_1.y;
                        row_max = chosen_1;
                        row_sum = new_sum_1;
                    }
                    alignas(8) float stats[2];
                    stats[0] = row_max;
                    stats[1] = row_sum;
                    asm volatile(
                        "tcgen05.st.sync.aligned.32x32b.x2.b32"
                        " [%0], {%1, %2};"
                        :: "r"(s_addr + 2), "f"(stats[0]), "f"(stats[1]));
                    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(stats_full_addr + (stage) * 8);
                } else {
                    __syncwarp();
                    if (elect_sync()) {
                        mbarrier_arrive(clc_empty_addr);
                    }
                }
                mbarrier_wait(clc_full_addr, _phase_clc_full);
                uint32_t valid = 0;
                uint32_t ctaid_x;
                uint32_t ctaid_y;
                uint32_t ctaid_z;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.acquire.cta.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_r;\n\t"
                    "}\n"
                    : "=r"(ctaid_x), "=r"(ctaid_y), "=r"(ctaid_z), "=r"(valid)
                    : "r"(clc_payload_addr + 0 * 16 + 0 * 16)
                    : "memory");
                if (valid == 0) {
                    break;
                }
                work = ctaid_x;
                _phase_clc_full ^= 1;
            }
        }
    }
    // ---- Role: correction ----
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 88;");
        { // correction_main
            unsigned int work_1 = blockIdx.x;
            unsigned int _phase_scale_full_0 = 0;
            unsigned int _phase_scale_full_1 = 0;
            unsigned int _phase_o_full_0 = 0;
            unsigned int _phase_o_full_1 = 0;
            unsigned int _phase_stats_full_0 = 0;
            unsigned int _phase_epi_empty_0_1 = 1;
            unsigned int _phase_stats_full_1 = 0;
            unsigned int _phase_epi_empty_1 = 1;
            unsigned int _phase_clc_full_1 = 0;
            #pragma unroll 1
            for (unsigned int work_iter_1 = 0; work_iter_1 < num_work; work_iter_1++) {
                unsigned int q_tiles_1 = ((seqlen_q > 0) ? (unsigned int)((seqlen_q + 255) / 256) : 1);
                unsigned int q_tile_1 = work_1 % q_tiles_1;
                unsigned int bh_q_1 = work_1 / q_tiles_1;
                int batch_1 = (int)bh_q_1 / num_q_heads;
                int h_q_1 = (int)bh_q_1 % num_q_heads;
                int group_1 = num_q_heads / num_kv_heads;
                unsigned int bh_kv_1 = (unsigned int)(batch_1 * num_kv_heads + h_q_1 / group_1);
                int q_start_1 = ((is_varlen != 0) ? cu_seqlens_q[batch_1] : 0);
                int s_q_1 = ((is_varlen != 0) ? cu_seqlens_q[batch_1 + 1] - q_start_1 : seqlen_q);
                int s_kv_1 = ((is_varlen != 0) ? cu_seqlens_kv[batch_1 + 1] - cu_seqlens_kv[batch_1] : seqlen_kv);
                unsigned int q_row_1 = q_tile_1 * 256;
                unsigned int count_1 = 0;
                if ((int)q_row_1 < s_q_1 && s_kv_1 > 0) {
                    if (is_causal != 0) {
                        int q_end_1 = (((int)q_row_1 + 256 < s_q_1) ? (int)q_row_1 + 256 : s_q_1);
                        int max_k_1 = q_end_1 + (s_kv_1 - s_q_1);
                        if (max_k_1 > s_kv_1) {
                            max_k_1 = s_kv_1;
                        }
                        count_1 = ((max_k_1 > 0) ? (unsigned int)((max_k_1 + 127) / 128) : 0);
                    } else {
                        count_1 = (unsigned int)((s_kv_1 + 127) / 128);
                    }
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(clc_empty_addr);
                }
                if (count_1 > 0) {
                    mbarrier_wait(scale_full_addr, _phase_scale_full_0);
                    _phase_scale_full_0 ^= 1;
                    mbarrier_wait(scale_full_addr + 8, _phase_scale_full_1);
                    _phase_scale_full_1 ^= 1;
                    mbarrier_arrive(p_full_addr);
                    mbarrier_arrive(p_full_addr + 8);
                    #pragma unroll 1
                    for (unsigned int n_block_2 = 1; n_block_2 < count_1; n_block_2++) {
                        mbarrier_wait(scale_full_addr, _phase_scale_full_0);
                        _phase_scale_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float _tmem_load_0[1];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x1.b32"
                            " {%0}, [%1];"
                            : "=f"(_tmem_load_0[0])
                            : "r"(taddr + (unsigned int)(warp % 4 * 32 << 16)));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        float alpha_2 = _tmem_load_0[0];
                        int skip_rescale = __all_sync(0xFFFFFFFF, alpha_2 == 1.0f);
                        mbarrier_wait(o_full_addr, _phase_o_full_0);
                        _phase_o_full_0 ^= 1;
                        if (skip_rescale == 0) {
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            #pragma unroll
                            for (int col = 0; col < 8; col++) {
                                int addr = taddr + (unsigned int)256 + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(col * 16);
                                alignas(8) float _tmem_load_1[16];
                                tmem_ld_x16(&_tmem_load_1[0], addr);
                                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                const float2 _scale2_0 = {alpha_2, alpha_2};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_1)[_ls], _scale2_0);
                                tmem_st_x16_f32(addr, _tmem_load_1);
                            }
                            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(p_full_addr);
                        mbarrier_wait(scale_full_addr + 8, _phase_scale_full_1);
                        _phase_scale_full_1 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        alignas(8) float _tmem_load_0_0[1];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x1.b32"
                            " {%0}, [%1];"
                            : "=f"(_tmem_load_0_0[0])
                            : "r"(taddr + 128 + (unsigned int)(warp % 4 * 32 << 16)));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        float alpha_0 = _tmem_load_0_0[0];
                        int skip_rescale_0 = __all_sync(0xFFFFFFFF, alpha_0 == 1.0f);
                        mbarrier_wait(o_full_addr + 8, _phase_o_full_1);
                        _phase_o_full_1 ^= 1;
                        if (skip_rescale_0 == 0) {
                            asm volatile("tcgen05.fence::after_thread_sync;");
                            #pragma unroll
                            for (int col_1 = 0; col_1 < 8; col_1++) {
                                int addr_1 = taddr + (unsigned int)384 + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(col_1 * 16);
                                alignas(8) float _tmem_load_1_1[16];
                                tmem_ld_x16(&_tmem_load_1_1[0], addr_1);
                                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                                const float2 _scale2_1 = {alpha_0, alpha_0};
                                #pragma unroll
                                for (int _ls = 0; _ls < 8; _ls++)
                                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(_tmem_load_1_1)[_ls], _scale2_1);
                                tmem_st_x16_f32(addr_1, _tmem_load_1_1);
                            }
                            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                        }
                        asm volatile("tcgen05.fence::before_thread_sync;");
                        mbarrier_arrive(p_full_addr + 8);
                    }
                    mbarrier_wait(stats_full_addr, _phase_stats_full_0);
                    _phase_stats_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) float tmem_load[2];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x2.b32"
                        " {%0, %1}, [%2];"
                        : "=f"(tmem_load[0]), "=f"(tmem_load[1])
                        : "r"(taddr + (unsigned int)(warp % 4 * 32 << 16) + 2));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    float final_sum = tmem_load[1];
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(score_reuse_addr);
                    mbarrier_wait(o_full_addr, _phase_o_full_0);
                    _phase_o_full_0 ^= 1;
                    mbarrier_wait(epi_empty_addr, _phase_epi_empty_0_1);
                    _phase_epi_empty_0_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int has_mass = ((final_sum > 0.0f && final_sum == final_sum) ? 1 : 0);
                    float _rcp_2 = approx_rcp(final_sum);
                    float inv_sum = ((has_mass == 1) ? _rcp_2 : 0.0f);
                    int stage_row0 = (int)q_row_1;
                    int use_direct = ((is_varlen != 0 && stage_row0 + 128 > s_q_1) ? 1 : 0);
                    int my_row_1 = stage_row0 + (int)(warp % 4 * 32 + lane);
                    int batch_0 = (int)bh_q_1 / num_q_heads;
                    int h_q_0 = (int)bh_q_1 % num_q_heads;
                    int o_row_off = ((is_varlen != 0) ? (q_start_1 + my_row_1) * o_stride_s : batch_0 * o_stride_b + my_row_1 * o_stride_s) + h_q_0 * o_stride_h;
                    #pragma unroll
                    for (int col_2 = 0; col_2 < 2; col_2++) {
                        int addr_2 = taddr + (unsigned int)256 + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(col_2 * 32);
                        alignas(8) float tmem_load_0[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(tmem_load_0[0]), "=f"(tmem_load_0[1]), "=f"(tmem_load_0[2]), "=f"(tmem_load_0[3]), "=f"(tmem_load_0[4]), "=f"(tmem_load_0[5]), "=f"(tmem_load_0[6]), "=f"(tmem_load_0[7]), "=f"(tmem_load_0[8]), "=f"(tmem_load_0[9]), "=f"(tmem_load_0[10]), "=f"(tmem_load_0[11]), "=f"(tmem_load_0[12]), "=f"(tmem_load_0[13]), "=f"(tmem_load_0[14]), "=f"(tmem_load_0[15]), "=f"(tmem_load_0[16]), "=f"(tmem_load_0[17]), "=f"(tmem_load_0[18]), "=f"(tmem_load_0[19]), "=f"(tmem_load_0[20]), "=f"(tmem_load_0[21]), "=f"(tmem_load_0[22]), "=f"(tmem_load_0[23]), "=f"(tmem_load_0[24]), "=f"(tmem_load_0[25]), "=f"(tmem_load_0[26]), "=f"(tmem_load_0[27]), "=f"(tmem_load_0[28]), "=f"(tmem_load_0[29]), "=f"(tmem_load_0[30]), "=f"(tmem_load_0[31])
                            : "r"(addr_2));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int chan_base = (int)bh_kv_1 * 128 + col_2 * 32;
                        alignas(8) float vs4_0[4];
                        alignas(8) float vm4_0[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + chan_base + 0);
                            vs4_0[0 + 0] = _v4.x;
                            vs4_0[0 + 1] = _v4.y;
                            vs4_0[0 + 2] = _v4.z;
                            vs4_0[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + chan_base + 0);
                            vm4_0[0 + 0] = _v4.x;
                            vm4_0[0 + 1] = _v4.y;
                            vm4_0[0 + 2] = _v4.z;
                            vm4_0[0 + 3] = _v4.w;
                        }
                        tmem_load_0[0] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[0] * inv_sum, vs4_0[0], vm4_0[0]) : 0.0f);
                        tmem_load_0[1] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[1] * inv_sum, vs4_0[1], vm4_0[1]) : 0.0f);
                        tmem_load_0[2] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[2] * inv_sum, vs4_0[2], vm4_0[2]) : 0.0f);
                        tmem_load_0[3] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[3] * inv_sum, vs4_0[3], vm4_0[3]) : 0.0f);
                        alignas(8) float vs4_1[4];
                        alignas(8) float vm4_1[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 4) + 0);
                            vs4_1[0 + 0] = _v4.x;
                            vs4_1[0 + 1] = _v4.y;
                            vs4_1[0 + 2] = _v4.z;
                            vs4_1[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 4) + 0);
                            vm4_1[0 + 0] = _v4.x;
                            vm4_1[0 + 1] = _v4.y;
                            vm4_1[0 + 2] = _v4.z;
                            vm4_1[0 + 3] = _v4.w;
                        }
                        tmem_load_0[4] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[4] * inv_sum, vs4_1[0], vm4_1[0]) : 0.0f);
                        tmem_load_0[5] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[5] * inv_sum, vs4_1[1], vm4_1[1]) : 0.0f);
                        tmem_load_0[6] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[6] * inv_sum, vs4_1[2], vm4_1[2]) : 0.0f);
                        tmem_load_0[7] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[7] * inv_sum, vs4_1[3], vm4_1[3]) : 0.0f);
                        alignas(8) float vs4_2[4];
                        alignas(8) float vm4_2[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 8) + 0);
                            vs4_2[0 + 0] = _v4.x;
                            vs4_2[0 + 1] = _v4.y;
                            vs4_2[0 + 2] = _v4.z;
                            vs4_2[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 8) + 0);
                            vm4_2[0 + 0] = _v4.x;
                            vm4_2[0 + 1] = _v4.y;
                            vm4_2[0 + 2] = _v4.z;
                            vm4_2[0 + 3] = _v4.w;
                        }
                        tmem_load_0[8] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[8] * inv_sum, vs4_2[0], vm4_2[0]) : 0.0f);
                        tmem_load_0[9] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[9] * inv_sum, vs4_2[1], vm4_2[1]) : 0.0f);
                        tmem_load_0[10] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[10] * inv_sum, vs4_2[2], vm4_2[2]) : 0.0f);
                        tmem_load_0[11] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[11] * inv_sum, vs4_2[3], vm4_2[3]) : 0.0f);
                        alignas(8) float vs4_3[4];
                        alignas(8) float vm4_3[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 12) + 0);
                            vs4_3[0 + 0] = _v4.x;
                            vs4_3[0 + 1] = _v4.y;
                            vs4_3[0 + 2] = _v4.z;
                            vs4_3[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 12) + 0);
                            vm4_3[0 + 0] = _v4.x;
                            vm4_3[0 + 1] = _v4.y;
                            vm4_3[0 + 2] = _v4.z;
                            vm4_3[0 + 3] = _v4.w;
                        }
                        tmem_load_0[12] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[12] * inv_sum, vs4_3[0], vm4_3[0]) : 0.0f);
                        tmem_load_0[13] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[13] * inv_sum, vs4_3[1], vm4_3[1]) : 0.0f);
                        tmem_load_0[14] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[14] * inv_sum, vs4_3[2], vm4_3[2]) : 0.0f);
                        tmem_load_0[15] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[15] * inv_sum, vs4_3[3], vm4_3[3]) : 0.0f);
                        alignas(8) float vs4_4[4];
                        alignas(8) float vm4_4[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 16) + 0);
                            vs4_4[0 + 0] = _v4.x;
                            vs4_4[0 + 1] = _v4.y;
                            vs4_4[0 + 2] = _v4.z;
                            vs4_4[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 16) + 0);
                            vm4_4[0 + 0] = _v4.x;
                            vm4_4[0 + 1] = _v4.y;
                            vm4_4[0 + 2] = _v4.z;
                            vm4_4[0 + 3] = _v4.w;
                        }
                        tmem_load_0[16] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[16] * inv_sum, vs4_4[0], vm4_4[0]) : 0.0f);
                        tmem_load_0[17] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[17] * inv_sum, vs4_4[1], vm4_4[1]) : 0.0f);
                        tmem_load_0[18] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[18] * inv_sum, vs4_4[2], vm4_4[2]) : 0.0f);
                        tmem_load_0[19] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[19] * inv_sum, vs4_4[3], vm4_4[3]) : 0.0f);
                        alignas(8) float vs4_5[4];
                        alignas(8) float vm4_5[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 20) + 0);
                            vs4_5[0 + 0] = _v4.x;
                            vs4_5[0 + 1] = _v4.y;
                            vs4_5[0 + 2] = _v4.z;
                            vs4_5[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 20) + 0);
                            vm4_5[0 + 0] = _v4.x;
                            vm4_5[0 + 1] = _v4.y;
                            vm4_5[0 + 2] = _v4.z;
                            vm4_5[0 + 3] = _v4.w;
                        }
                        tmem_load_0[20] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[20] * inv_sum, vs4_5[0], vm4_5[0]) : 0.0f);
                        tmem_load_0[21] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[21] * inv_sum, vs4_5[1], vm4_5[1]) : 0.0f);
                        tmem_load_0[22] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[22] * inv_sum, vs4_5[2], vm4_5[2]) : 0.0f);
                        tmem_load_0[23] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[23] * inv_sum, vs4_5[3], vm4_5[3]) : 0.0f);
                        alignas(8) float vs4_6[4];
                        alignas(8) float vm4_6[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 24) + 0);
                            vs4_6[0 + 0] = _v4.x;
                            vs4_6[0 + 1] = _v4.y;
                            vs4_6[0 + 2] = _v4.z;
                            vs4_6[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 24) + 0);
                            vm4_6[0 + 0] = _v4.x;
                            vm4_6[0 + 1] = _v4.y;
                            vm4_6[0 + 2] = _v4.z;
                            vm4_6[0 + 3] = _v4.w;
                        }
                        tmem_load_0[24] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[24] * inv_sum, vs4_6[0], vm4_6[0]) : 0.0f);
                        tmem_load_0[25] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[25] * inv_sum, vs4_6[1], vm4_6[1]) : 0.0f);
                        tmem_load_0[26] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[26] * inv_sum, vs4_6[2], vm4_6[2]) : 0.0f);
                        tmem_load_0[27] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[27] * inv_sum, vs4_6[3], vm4_6[3]) : 0.0f);
                        alignas(8) float vs4_7[4];
                        alignas(8) float vm4_7[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base + 28) + 0);
                            vs4_7[0 + 0] = _v4.x;
                            vs4_7[0 + 1] = _v4.y;
                            vs4_7[0 + 2] = _v4.z;
                            vs4_7[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base + 28) + 0);
                            vm4_7[0 + 0] = _v4.x;
                            vm4_7[0 + 1] = _v4.y;
                            vm4_7[0 + 2] = _v4.z;
                            vm4_7[0 + 3] = _v4.w;
                        }
                        tmem_load_0[28] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[28] * inv_sum, vs4_7[0], vm4_7[0]) : 0.0f);
                        tmem_load_0[29] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[29] * inv_sum, vs4_7[1], vm4_7[1]) : 0.0f);
                        tmem_load_0[30] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[30] * inv_sum, vs4_7[2], vm4_7[2]) : 0.0f);
                        tmem_load_0[31] = ((has_mass == 1) ? __fmaf_rn(tmem_load_0[31] * inv_sum, vs4_7[3], vm4_7[3]) : 0.0f);
                        alignas(8) unsigned int tmem_load_bf16[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(tmem_load_0[_lp*2 + 0], tmem_load_0[_lp*2+1 + 0]));
                            tmem_load_bf16[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (use_direct == 0) {
                            #pragma unroll
                            for (int quad = 0; quad < 4; quad++) {
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_o00_addr + (unsigned int)((warp % 4 * 32 + lane) * 128 + (col_2 * 64 + quad * 16) ^ ((warp % 4 * 32 + lane) * 128 + (col_2 * 64 + quad * 16) >> 7 & 7) << 4))), "r"(tmem_load_bf16[quad * 4]), "r"(tmem_load_bf16[quad * 4 + 1]), "r"(tmem_load_bf16[quad * 4 + 2]), "r"(tmem_load_bf16[quad * 4 + 3]) : "memory");
                            }
                        } else if (my_row_1 < s_q_1) {
                            int col_off = o_row_off + col_2 * 32;
                            #pragma unroll
                            for (int quad_1 = 0; quad_1 < 4; quad_1++) {
                                alignas(8) unsigned int q_pack[4];
                                q_pack[0] = tmem_load_bf16[quad_1 * 4];
                                q_pack[1] = tmem_load_bf16[quad_1 * 4 + 1];
                                q_pack[2] = tmem_load_bf16[quad_1 * 4 + 2];
                                q_pack[3] = tmem_load_bf16[quad_1 * 4 + 3];
                                reinterpret_cast<int4*>(O_ptr + (col_off + quad_1 * 8))[0] = reinterpret_cast<int4*>(q_pack)[0];
                            }
                        }
                    }
                    if (use_direct == 0) {
                        asm volatile("fence.proxy.async;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(epi_full_addr);
                    #pragma unroll
                    for (int col_3 = 0; col_3 < 2; col_3++) {
                        int addr_3 = taddr + (unsigned int)320 + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(col_3 * 32);
                        alignas(8) float tmem_load_1[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(tmem_load_1[0]), "=f"(tmem_load_1[1]), "=f"(tmem_load_1[2]), "=f"(tmem_load_1[3]), "=f"(tmem_load_1[4]), "=f"(tmem_load_1[5]), "=f"(tmem_load_1[6]), "=f"(tmem_load_1[7]), "=f"(tmem_load_1[8]), "=f"(tmem_load_1[9]), "=f"(tmem_load_1[10]), "=f"(tmem_load_1[11]), "=f"(tmem_load_1[12]), "=f"(tmem_load_1[13]), "=f"(tmem_load_1[14]), "=f"(tmem_load_1[15]), "=f"(tmem_load_1[16]), "=f"(tmem_load_1[17]), "=f"(tmem_load_1[18]), "=f"(tmem_load_1[19]), "=f"(tmem_load_1[20]), "=f"(tmem_load_1[21]), "=f"(tmem_load_1[22]), "=f"(tmem_load_1[23]), "=f"(tmem_load_1[24]), "=f"(tmem_load_1[25]), "=f"(tmem_load_1[26]), "=f"(tmem_load_1[27]), "=f"(tmem_load_1[28]), "=f"(tmem_load_1[29]), "=f"(tmem_load_1[30]), "=f"(tmem_load_1[31])
                            : "r"(addr_3));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int chan_base_1 = (int)bh_kv_1 * 128 + 64 + col_3 * 32;
                        alignas(8) float vs4_8[4];
                        alignas(8) float vm4_8[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + chan_base_1 + 0);
                            vs4_8[0 + 0] = _v4.x;
                            vs4_8[0 + 1] = _v4.y;
                            vs4_8[0 + 2] = _v4.z;
                            vs4_8[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + chan_base_1 + 0);
                            vm4_8[0 + 0] = _v4.x;
                            vm4_8[0 + 1] = _v4.y;
                            vm4_8[0 + 2] = _v4.z;
                            vm4_8[0 + 3] = _v4.w;
                        }
                        tmem_load_1[0] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[0] * inv_sum, vs4_8[0], vm4_8[0]) : 0.0f);
                        tmem_load_1[1] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[1] * inv_sum, vs4_8[1], vm4_8[1]) : 0.0f);
                        tmem_load_1[2] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[2] * inv_sum, vs4_8[2], vm4_8[2]) : 0.0f);
                        tmem_load_1[3] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[3] * inv_sum, vs4_8[3], vm4_8[3]) : 0.0f);
                        alignas(8) float vs4_9[4];
                        alignas(8) float vm4_9[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 4) + 0);
                            vs4_9[0 + 0] = _v4.x;
                            vs4_9[0 + 1] = _v4.y;
                            vs4_9[0 + 2] = _v4.z;
                            vs4_9[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 4) + 0);
                            vm4_9[0 + 0] = _v4.x;
                            vm4_9[0 + 1] = _v4.y;
                            vm4_9[0 + 2] = _v4.z;
                            vm4_9[0 + 3] = _v4.w;
                        }
                        tmem_load_1[4] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[4] * inv_sum, vs4_9[0], vm4_9[0]) : 0.0f);
                        tmem_load_1[5] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[5] * inv_sum, vs4_9[1], vm4_9[1]) : 0.0f);
                        tmem_load_1[6] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[6] * inv_sum, vs4_9[2], vm4_9[2]) : 0.0f);
                        tmem_load_1[7] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[7] * inv_sum, vs4_9[3], vm4_9[3]) : 0.0f);
                        alignas(8) float vs4_10[4];
                        alignas(8) float vm4_10[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 8) + 0);
                            vs4_10[0 + 0] = _v4.x;
                            vs4_10[0 + 1] = _v4.y;
                            vs4_10[0 + 2] = _v4.z;
                            vs4_10[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 8) + 0);
                            vm4_10[0 + 0] = _v4.x;
                            vm4_10[0 + 1] = _v4.y;
                            vm4_10[0 + 2] = _v4.z;
                            vm4_10[0 + 3] = _v4.w;
                        }
                        tmem_load_1[8] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[8] * inv_sum, vs4_10[0], vm4_10[0]) : 0.0f);
                        tmem_load_1[9] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[9] * inv_sum, vs4_10[1], vm4_10[1]) : 0.0f);
                        tmem_load_1[10] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[10] * inv_sum, vs4_10[2], vm4_10[2]) : 0.0f);
                        tmem_load_1[11] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[11] * inv_sum, vs4_10[3], vm4_10[3]) : 0.0f);
                        alignas(8) float vs4_11[4];
                        alignas(8) float vm4_11[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 12) + 0);
                            vs4_11[0 + 0] = _v4.x;
                            vs4_11[0 + 1] = _v4.y;
                            vs4_11[0 + 2] = _v4.z;
                            vs4_11[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 12) + 0);
                            vm4_11[0 + 0] = _v4.x;
                            vm4_11[0 + 1] = _v4.y;
                            vm4_11[0 + 2] = _v4.z;
                            vm4_11[0 + 3] = _v4.w;
                        }
                        tmem_load_1[12] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[12] * inv_sum, vs4_11[0], vm4_11[0]) : 0.0f);
                        tmem_load_1[13] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[13] * inv_sum, vs4_11[1], vm4_11[1]) : 0.0f);
                        tmem_load_1[14] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[14] * inv_sum, vs4_11[2], vm4_11[2]) : 0.0f);
                        tmem_load_1[15] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[15] * inv_sum, vs4_11[3], vm4_11[3]) : 0.0f);
                        alignas(8) float vs4_12[4];
                        alignas(8) float vm4_12[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 16) + 0);
                            vs4_12[0 + 0] = _v4.x;
                            vs4_12[0 + 1] = _v4.y;
                            vs4_12[0 + 2] = _v4.z;
                            vs4_12[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 16) + 0);
                            vm4_12[0 + 0] = _v4.x;
                            vm4_12[0 + 1] = _v4.y;
                            vm4_12[0 + 2] = _v4.z;
                            vm4_12[0 + 3] = _v4.w;
                        }
                        tmem_load_1[16] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[16] * inv_sum, vs4_12[0], vm4_12[0]) : 0.0f);
                        tmem_load_1[17] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[17] * inv_sum, vs4_12[1], vm4_12[1]) : 0.0f);
                        tmem_load_1[18] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[18] * inv_sum, vs4_12[2], vm4_12[2]) : 0.0f);
                        tmem_load_1[19] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[19] * inv_sum, vs4_12[3], vm4_12[3]) : 0.0f);
                        alignas(8) float vs4_13[4];
                        alignas(8) float vm4_13[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 20) + 0);
                            vs4_13[0 + 0] = _v4.x;
                            vs4_13[0 + 1] = _v4.y;
                            vs4_13[0 + 2] = _v4.z;
                            vs4_13[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 20) + 0);
                            vm4_13[0 + 0] = _v4.x;
                            vm4_13[0 + 1] = _v4.y;
                            vm4_13[0 + 2] = _v4.z;
                            vm4_13[0 + 3] = _v4.w;
                        }
                        tmem_load_1[20] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[20] * inv_sum, vs4_13[0], vm4_13[0]) : 0.0f);
                        tmem_load_1[21] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[21] * inv_sum, vs4_13[1], vm4_13[1]) : 0.0f);
                        tmem_load_1[22] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[22] * inv_sum, vs4_13[2], vm4_13[2]) : 0.0f);
                        tmem_load_1[23] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[23] * inv_sum, vs4_13[3], vm4_13[3]) : 0.0f);
                        alignas(8) float vs4_14[4];
                        alignas(8) float vm4_14[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 24) + 0);
                            vs4_14[0 + 0] = _v4.x;
                            vs4_14[0 + 1] = _v4.y;
                            vs4_14[0 + 2] = _v4.z;
                            vs4_14[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 24) + 0);
                            vm4_14[0 + 0] = _v4.x;
                            vm4_14[0 + 1] = _v4.y;
                            vm4_14[0 + 2] = _v4.z;
                            vm4_14[0 + 3] = _v4.w;
                        }
                        tmem_load_1[24] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[24] * inv_sum, vs4_14[0], vm4_14[0]) : 0.0f);
                        tmem_load_1[25] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[25] * inv_sum, vs4_14[1], vm4_14[1]) : 0.0f);
                        tmem_load_1[26] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[26] * inv_sum, vs4_14[2], vm4_14[2]) : 0.0f);
                        tmem_load_1[27] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[27] * inv_sum, vs4_14[3], vm4_14[3]) : 0.0f);
                        alignas(8) float vs4_15[4];
                        alignas(8) float vm4_15[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_1 + 28) + 0);
                            vs4_15[0 + 0] = _v4.x;
                            vs4_15[0 + 1] = _v4.y;
                            vs4_15[0 + 2] = _v4.z;
                            vs4_15[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_1 + 28) + 0);
                            vm4_15[0 + 0] = _v4.x;
                            vm4_15[0 + 1] = _v4.y;
                            vm4_15[0 + 2] = _v4.z;
                            vm4_15[0 + 3] = _v4.w;
                        }
                        tmem_load_1[28] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[28] * inv_sum, vs4_15[0], vm4_15[0]) : 0.0f);
                        tmem_load_1[29] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[29] * inv_sum, vs4_15[1], vm4_15[1]) : 0.0f);
                        tmem_load_1[30] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[30] * inv_sum, vs4_15[2], vm4_15[2]) : 0.0f);
                        tmem_load_1[31] = ((has_mass == 1) ? __fmaf_rn(tmem_load_1[31] * inv_sum, vs4_15[3], vm4_15[3]) : 0.0f);
                        alignas(8) unsigned int tmem_load_bf16_1[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(tmem_load_1[_lp*2 + 0], tmem_load_1[_lp*2+1 + 0]));
                            tmem_load_bf16_1[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (use_direct == 0) {
                            #pragma unroll
                            for (int quad_2 = 0; quad_2 < 4; quad_2++) {
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_o01_addr + (unsigned int)((warp % 4 * 32 + lane) * 128 + (col_3 * 64 + quad_2 * 16) ^ ((warp % 4 * 32 + lane) * 128 + (col_3 * 64 + quad_2 * 16) >> 7 & 7) << 4))), "r"(tmem_load_bf16_1[quad_2 * 4]), "r"(tmem_load_bf16_1[quad_2 * 4 + 1]), "r"(tmem_load_bf16_1[quad_2 * 4 + 2]), "r"(tmem_load_bf16_1[quad_2 * 4 + 3]) : "memory");
                            }
                        } else if (my_row_1 < s_q_1) {
                            int col_off_1 = o_row_off + 64 + col_3 * 32;
                            #pragma unroll
                            for (int quad_3 = 0; quad_3 < 4; quad_3++) {
                                alignas(8) unsigned int q_pack_1[4];
                                q_pack_1[0] = tmem_load_bf16_1[quad_3 * 4];
                                q_pack_1[1] = tmem_load_bf16_1[quad_3 * 4 + 1];
                                q_pack_1[2] = tmem_load_bf16_1[quad_3 * 4 + 2];
                                q_pack_1[3] = tmem_load_bf16_1[quad_3 * 4 + 3];
                                reinterpret_cast<int4*>(O_ptr + (col_off_1 + quad_3 * 8))[0] = reinterpret_cast<int4*>(q_pack_1)[0];
                            }
                        }
                    }
                    if (use_direct == 0) {
                        asm volatile("fence.proxy.async;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(epi_full_addr + 8);
                    mbarrier_wait(stats_full_addr + 8, _phase_stats_full_1);
                    _phase_stats_full_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    alignas(8) float tmem_load_2[2];
                    asm volatile(
                        "tcgen05.ld.sync.aligned.32x32b.x2.b32"
                        " {%0, %1}, [%2];"
                        : "=f"(tmem_load_2[0]), "=f"(tmem_load_2[1])
                        : "r"(taddr + 128 + (unsigned int)(warp % 4 * 32 << 16) + 2));
                    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                    float final_sum_0 = tmem_load_2[1];
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(score_reuse_addr + 8);
                    mbarrier_wait(o_full_addr + 8, _phase_o_full_1);
                    _phase_o_full_1 ^= 1;
                    mbarrier_wait(epi_empty_addr + 8, _phase_epi_empty_1);
                    _phase_epi_empty_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int has_mass_0 = ((final_sum_0 > 0.0f && final_sum_0 == final_sum_0) ? 1 : 0);
                    float _rcp_35 = approx_rcp(final_sum_0);
                    float inv_sum_0 = ((has_mass_0 == 1) ? _rcp_35 : 0.0f);
                    int stage_row0_0 = (int)q_row_1 + 128;
                    int use_direct_0 = ((is_varlen != 0 && stage_row0_0 + 128 > s_q_1) ? 1 : 0);
                    int my_row_0 = stage_row0_0 + (int)(warp % 4 * 32 + lane);
                    int batch_1_1 = (int)bh_q_1 / num_q_heads;
                    int h_q_1_1 = (int)bh_q_1 % num_q_heads;
                    int o_row_off_0 = ((is_varlen != 0) ? (q_start_1 + my_row_0) * o_stride_s : batch_1_1 * o_stride_b + my_row_0 * o_stride_s) + h_q_1_1 * o_stride_h;
                    #pragma unroll
                    for (int col_4 = 0; col_4 < 2; col_4++) {
                        int addr_4 = taddr + (unsigned int)384 + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(col_4 * 32);
                        alignas(8) float tmem_load_3[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(tmem_load_3[0]), "=f"(tmem_load_3[1]), "=f"(tmem_load_3[2]), "=f"(tmem_load_3[3]), "=f"(tmem_load_3[4]), "=f"(tmem_load_3[5]), "=f"(tmem_load_3[6]), "=f"(tmem_load_3[7]), "=f"(tmem_load_3[8]), "=f"(tmem_load_3[9]), "=f"(tmem_load_3[10]), "=f"(tmem_load_3[11]), "=f"(tmem_load_3[12]), "=f"(tmem_load_3[13]), "=f"(tmem_load_3[14]), "=f"(tmem_load_3[15]), "=f"(tmem_load_3[16]), "=f"(tmem_load_3[17]), "=f"(tmem_load_3[18]), "=f"(tmem_load_3[19]), "=f"(tmem_load_3[20]), "=f"(tmem_load_3[21]), "=f"(tmem_load_3[22]), "=f"(tmem_load_3[23]), "=f"(tmem_load_3[24]), "=f"(tmem_load_3[25]), "=f"(tmem_load_3[26]), "=f"(tmem_load_3[27]), "=f"(tmem_load_3[28]), "=f"(tmem_load_3[29]), "=f"(tmem_load_3[30]), "=f"(tmem_load_3[31])
                            : "r"(addr_4));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int chan_base_2 = (int)bh_kv_1 * 128 + col_4 * 32;
                        alignas(8) float vs4_16[4];
                        alignas(8) float vm4_16[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + chan_base_2 + 0);
                            vs4_16[0 + 0] = _v4.x;
                            vs4_16[0 + 1] = _v4.y;
                            vs4_16[0 + 2] = _v4.z;
                            vs4_16[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + chan_base_2 + 0);
                            vm4_16[0 + 0] = _v4.x;
                            vm4_16[0 + 1] = _v4.y;
                            vm4_16[0 + 2] = _v4.z;
                            vm4_16[0 + 3] = _v4.w;
                        }
                        tmem_load_3[0] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[0] * inv_sum_0, vs4_16[0], vm4_16[0]) : 0.0f);
                        tmem_load_3[1] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[1] * inv_sum_0, vs4_16[1], vm4_16[1]) : 0.0f);
                        tmem_load_3[2] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[2] * inv_sum_0, vs4_16[2], vm4_16[2]) : 0.0f);
                        tmem_load_3[3] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[3] * inv_sum_0, vs4_16[3], vm4_16[3]) : 0.0f);
                        alignas(8) float vs4_17[4];
                        alignas(8) float vm4_17[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 4) + 0);
                            vs4_17[0 + 0] = _v4.x;
                            vs4_17[0 + 1] = _v4.y;
                            vs4_17[0 + 2] = _v4.z;
                            vs4_17[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 4) + 0);
                            vm4_17[0 + 0] = _v4.x;
                            vm4_17[0 + 1] = _v4.y;
                            vm4_17[0 + 2] = _v4.z;
                            vm4_17[0 + 3] = _v4.w;
                        }
                        tmem_load_3[4] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[4] * inv_sum_0, vs4_17[0], vm4_17[0]) : 0.0f);
                        tmem_load_3[5] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[5] * inv_sum_0, vs4_17[1], vm4_17[1]) : 0.0f);
                        tmem_load_3[6] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[6] * inv_sum_0, vs4_17[2], vm4_17[2]) : 0.0f);
                        tmem_load_3[7] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[7] * inv_sum_0, vs4_17[3], vm4_17[3]) : 0.0f);
                        alignas(8) float vs4_18[4];
                        alignas(8) float vm4_18[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 8) + 0);
                            vs4_18[0 + 0] = _v4.x;
                            vs4_18[0 + 1] = _v4.y;
                            vs4_18[0 + 2] = _v4.z;
                            vs4_18[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 8) + 0);
                            vm4_18[0 + 0] = _v4.x;
                            vm4_18[0 + 1] = _v4.y;
                            vm4_18[0 + 2] = _v4.z;
                            vm4_18[0 + 3] = _v4.w;
                        }
                        tmem_load_3[8] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[8] * inv_sum_0, vs4_18[0], vm4_18[0]) : 0.0f);
                        tmem_load_3[9] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[9] * inv_sum_0, vs4_18[1], vm4_18[1]) : 0.0f);
                        tmem_load_3[10] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[10] * inv_sum_0, vs4_18[2], vm4_18[2]) : 0.0f);
                        tmem_load_3[11] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[11] * inv_sum_0, vs4_18[3], vm4_18[3]) : 0.0f);
                        alignas(8) float vs4_19[4];
                        alignas(8) float vm4_19[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 12) + 0);
                            vs4_19[0 + 0] = _v4.x;
                            vs4_19[0 + 1] = _v4.y;
                            vs4_19[0 + 2] = _v4.z;
                            vs4_19[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 12) + 0);
                            vm4_19[0 + 0] = _v4.x;
                            vm4_19[0 + 1] = _v4.y;
                            vm4_19[0 + 2] = _v4.z;
                            vm4_19[0 + 3] = _v4.w;
                        }
                        tmem_load_3[12] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[12] * inv_sum_0, vs4_19[0], vm4_19[0]) : 0.0f);
                        tmem_load_3[13] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[13] * inv_sum_0, vs4_19[1], vm4_19[1]) : 0.0f);
                        tmem_load_3[14] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[14] * inv_sum_0, vs4_19[2], vm4_19[2]) : 0.0f);
                        tmem_load_3[15] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[15] * inv_sum_0, vs4_19[3], vm4_19[3]) : 0.0f);
                        alignas(8) float vs4_20[4];
                        alignas(8) float vm4_20[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 16) + 0);
                            vs4_20[0 + 0] = _v4.x;
                            vs4_20[0 + 1] = _v4.y;
                            vs4_20[0 + 2] = _v4.z;
                            vs4_20[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 16) + 0);
                            vm4_20[0 + 0] = _v4.x;
                            vm4_20[0 + 1] = _v4.y;
                            vm4_20[0 + 2] = _v4.z;
                            vm4_20[0 + 3] = _v4.w;
                        }
                        tmem_load_3[16] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[16] * inv_sum_0, vs4_20[0], vm4_20[0]) : 0.0f);
                        tmem_load_3[17] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[17] * inv_sum_0, vs4_20[1], vm4_20[1]) : 0.0f);
                        tmem_load_3[18] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[18] * inv_sum_0, vs4_20[2], vm4_20[2]) : 0.0f);
                        tmem_load_3[19] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[19] * inv_sum_0, vs4_20[3], vm4_20[3]) : 0.0f);
                        alignas(8) float vs4_21[4];
                        alignas(8) float vm4_21[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 20) + 0);
                            vs4_21[0 + 0] = _v4.x;
                            vs4_21[0 + 1] = _v4.y;
                            vs4_21[0 + 2] = _v4.z;
                            vs4_21[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 20) + 0);
                            vm4_21[0 + 0] = _v4.x;
                            vm4_21[0 + 1] = _v4.y;
                            vm4_21[0 + 2] = _v4.z;
                            vm4_21[0 + 3] = _v4.w;
                        }
                        tmem_load_3[20] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[20] * inv_sum_0, vs4_21[0], vm4_21[0]) : 0.0f);
                        tmem_load_3[21] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[21] * inv_sum_0, vs4_21[1], vm4_21[1]) : 0.0f);
                        tmem_load_3[22] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[22] * inv_sum_0, vs4_21[2], vm4_21[2]) : 0.0f);
                        tmem_load_3[23] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[23] * inv_sum_0, vs4_21[3], vm4_21[3]) : 0.0f);
                        alignas(8) float vs4_22[4];
                        alignas(8) float vm4_22[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 24) + 0);
                            vs4_22[0 + 0] = _v4.x;
                            vs4_22[0 + 1] = _v4.y;
                            vs4_22[0 + 2] = _v4.z;
                            vs4_22[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 24) + 0);
                            vm4_22[0 + 0] = _v4.x;
                            vm4_22[0 + 1] = _v4.y;
                            vm4_22[0 + 2] = _v4.z;
                            vm4_22[0 + 3] = _v4.w;
                        }
                        tmem_load_3[24] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[24] * inv_sum_0, vs4_22[0], vm4_22[0]) : 0.0f);
                        tmem_load_3[25] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[25] * inv_sum_0, vs4_22[1], vm4_22[1]) : 0.0f);
                        tmem_load_3[26] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[26] * inv_sum_0, vs4_22[2], vm4_22[2]) : 0.0f);
                        tmem_load_3[27] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[27] * inv_sum_0, vs4_22[3], vm4_22[3]) : 0.0f);
                        alignas(8) float vs4_23[4];
                        alignas(8) float vm4_23[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_2 + 28) + 0);
                            vs4_23[0 + 0] = _v4.x;
                            vs4_23[0 + 1] = _v4.y;
                            vs4_23[0 + 2] = _v4.z;
                            vs4_23[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_2 + 28) + 0);
                            vm4_23[0 + 0] = _v4.x;
                            vm4_23[0 + 1] = _v4.y;
                            vm4_23[0 + 2] = _v4.z;
                            vm4_23[0 + 3] = _v4.w;
                        }
                        tmem_load_3[28] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[28] * inv_sum_0, vs4_23[0], vm4_23[0]) : 0.0f);
                        tmem_load_3[29] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[29] * inv_sum_0, vs4_23[1], vm4_23[1]) : 0.0f);
                        tmem_load_3[30] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[30] * inv_sum_0, vs4_23[2], vm4_23[2]) : 0.0f);
                        tmem_load_3[31] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_3[31] * inv_sum_0, vs4_23[3], vm4_23[3]) : 0.0f);
                        alignas(8) unsigned int tmem_load_bf16_2[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(tmem_load_3[_lp*2 + 0], tmem_load_3[_lp*2+1 + 0]));
                            tmem_load_bf16_2[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (use_direct_0 == 0) {
                            #pragma unroll
                            for (int quad_4 = 0; quad_4 < 4; quad_4++) {
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_o10_addr + (unsigned int)((warp % 4 * 32 + lane) * 128 + (col_4 * 64 + quad_4 * 16) ^ ((warp % 4 * 32 + lane) * 128 + (col_4 * 64 + quad_4 * 16) >> 7 & 7) << 4))), "r"(tmem_load_bf16_2[quad_4 * 4]), "r"(tmem_load_bf16_2[quad_4 * 4 + 1]), "r"(tmem_load_bf16_2[quad_4 * 4 + 2]), "r"(tmem_load_bf16_2[quad_4 * 4 + 3]) : "memory");
                            }
                        } else if (my_row_0 < s_q_1) {
                            int col_off_2 = o_row_off_0 + col_4 * 32;
                            #pragma unroll
                            for (int quad_5 = 0; quad_5 < 4; quad_5++) {
                                alignas(8) unsigned int q_pack_2[4];
                                q_pack_2[0] = tmem_load_bf16_2[quad_5 * 4];
                                q_pack_2[1] = tmem_load_bf16_2[quad_5 * 4 + 1];
                                q_pack_2[2] = tmem_load_bf16_2[quad_5 * 4 + 2];
                                q_pack_2[3] = tmem_load_bf16_2[quad_5 * 4 + 3];
                                reinterpret_cast<int4*>(O_ptr + (col_off_2 + quad_5 * 8))[0] = reinterpret_cast<int4*>(q_pack_2)[0];
                            }
                        }
                    }
                    if (use_direct_0 == 0) {
                        asm volatile("fence.proxy.async;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(epi_full_addr + 16);
                    #pragma unroll
                    for (int col_5 = 0; col_5 < 2; col_5++) {
                        int addr_5 = taddr + (unsigned int)448 + (unsigned int)(warp % 4 * 32 << 16) + (unsigned int)(col_5 * 32);
                        alignas(8) float tmem_load_4[32];
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(tmem_load_4[0]), "=f"(tmem_load_4[1]), "=f"(tmem_load_4[2]), "=f"(tmem_load_4[3]), "=f"(tmem_load_4[4]), "=f"(tmem_load_4[5]), "=f"(tmem_load_4[6]), "=f"(tmem_load_4[7]), "=f"(tmem_load_4[8]), "=f"(tmem_load_4[9]), "=f"(tmem_load_4[10]), "=f"(tmem_load_4[11]), "=f"(tmem_load_4[12]), "=f"(tmem_load_4[13]), "=f"(tmem_load_4[14]), "=f"(tmem_load_4[15]), "=f"(tmem_load_4[16]), "=f"(tmem_load_4[17]), "=f"(tmem_load_4[18]), "=f"(tmem_load_4[19]), "=f"(tmem_load_4[20]), "=f"(tmem_load_4[21]), "=f"(tmem_load_4[22]), "=f"(tmem_load_4[23]), "=f"(tmem_load_4[24]), "=f"(tmem_load_4[25]), "=f"(tmem_load_4[26]), "=f"(tmem_load_4[27]), "=f"(tmem_load_4[28]), "=f"(tmem_load_4[29]), "=f"(tmem_load_4[30]), "=f"(tmem_load_4[31])
                            : "r"(addr_5));
                        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                        int chan_base_3 = (int)bh_kv_1 * 128 + 64 + col_5 * 32;
                        alignas(8) float vs4_24[4];
                        alignas(8) float vm4_24[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + chan_base_3 + 0);
                            vs4_24[0 + 0] = _v4.x;
                            vs4_24[0 + 1] = _v4.y;
                            vs4_24[0 + 2] = _v4.z;
                            vs4_24[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + chan_base_3 + 0);
                            vm4_24[0 + 0] = _v4.x;
                            vm4_24[0 + 1] = _v4.y;
                            vm4_24[0 + 2] = _v4.z;
                            vm4_24[0 + 3] = _v4.w;
                        }
                        tmem_load_4[0] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[0] * inv_sum_0, vs4_24[0], vm4_24[0]) : 0.0f);
                        tmem_load_4[1] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[1] * inv_sum_0, vs4_24[1], vm4_24[1]) : 0.0f);
                        tmem_load_4[2] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[2] * inv_sum_0, vs4_24[2], vm4_24[2]) : 0.0f);
                        tmem_load_4[3] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[3] * inv_sum_0, vs4_24[3], vm4_24[3]) : 0.0f);
                        alignas(8) float vs4_25[4];
                        alignas(8) float vm4_25[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 4) + 0);
                            vs4_25[0 + 0] = _v4.x;
                            vs4_25[0 + 1] = _v4.y;
                            vs4_25[0 + 2] = _v4.z;
                            vs4_25[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 4) + 0);
                            vm4_25[0 + 0] = _v4.x;
                            vm4_25[0 + 1] = _v4.y;
                            vm4_25[0 + 2] = _v4.z;
                            vm4_25[0 + 3] = _v4.w;
                        }
                        tmem_load_4[4] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[4] * inv_sum_0, vs4_25[0], vm4_25[0]) : 0.0f);
                        tmem_load_4[5] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[5] * inv_sum_0, vs4_25[1], vm4_25[1]) : 0.0f);
                        tmem_load_4[6] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[6] * inv_sum_0, vs4_25[2], vm4_25[2]) : 0.0f);
                        tmem_load_4[7] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[7] * inv_sum_0, vs4_25[3], vm4_25[3]) : 0.0f);
                        alignas(8) float vs4_26[4];
                        alignas(8) float vm4_26[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 8) + 0);
                            vs4_26[0 + 0] = _v4.x;
                            vs4_26[0 + 1] = _v4.y;
                            vs4_26[0 + 2] = _v4.z;
                            vs4_26[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 8) + 0);
                            vm4_26[0 + 0] = _v4.x;
                            vm4_26[0 + 1] = _v4.y;
                            vm4_26[0 + 2] = _v4.z;
                            vm4_26[0 + 3] = _v4.w;
                        }
                        tmem_load_4[8] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[8] * inv_sum_0, vs4_26[0], vm4_26[0]) : 0.0f);
                        tmem_load_4[9] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[9] * inv_sum_0, vs4_26[1], vm4_26[1]) : 0.0f);
                        tmem_load_4[10] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[10] * inv_sum_0, vs4_26[2], vm4_26[2]) : 0.0f);
                        tmem_load_4[11] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[11] * inv_sum_0, vs4_26[3], vm4_26[3]) : 0.0f);
                        alignas(8) float vs4_27[4];
                        alignas(8) float vm4_27[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 12) + 0);
                            vs4_27[0 + 0] = _v4.x;
                            vs4_27[0 + 1] = _v4.y;
                            vs4_27[0 + 2] = _v4.z;
                            vs4_27[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 12) + 0);
                            vm4_27[0 + 0] = _v4.x;
                            vm4_27[0 + 1] = _v4.y;
                            vm4_27[0 + 2] = _v4.z;
                            vm4_27[0 + 3] = _v4.w;
                        }
                        tmem_load_4[12] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[12] * inv_sum_0, vs4_27[0], vm4_27[0]) : 0.0f);
                        tmem_load_4[13] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[13] * inv_sum_0, vs4_27[1], vm4_27[1]) : 0.0f);
                        tmem_load_4[14] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[14] * inv_sum_0, vs4_27[2], vm4_27[2]) : 0.0f);
                        tmem_load_4[15] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[15] * inv_sum_0, vs4_27[3], vm4_27[3]) : 0.0f);
                        alignas(8) float vs4_28[4];
                        alignas(8) float vm4_28[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 16) + 0);
                            vs4_28[0 + 0] = _v4.x;
                            vs4_28[0 + 1] = _v4.y;
                            vs4_28[0 + 2] = _v4.z;
                            vs4_28[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 16) + 0);
                            vm4_28[0 + 0] = _v4.x;
                            vm4_28[0 + 1] = _v4.y;
                            vm4_28[0 + 2] = _v4.z;
                            vm4_28[0 + 3] = _v4.w;
                        }
                        tmem_load_4[16] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[16] * inv_sum_0, vs4_28[0], vm4_28[0]) : 0.0f);
                        tmem_load_4[17] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[17] * inv_sum_0, vs4_28[1], vm4_28[1]) : 0.0f);
                        tmem_load_4[18] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[18] * inv_sum_0, vs4_28[2], vm4_28[2]) : 0.0f);
                        tmem_load_4[19] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[19] * inv_sum_0, vs4_28[3], vm4_28[3]) : 0.0f);
                        alignas(8) float vs4_29[4];
                        alignas(8) float vm4_29[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 20) + 0);
                            vs4_29[0 + 0] = _v4.x;
                            vs4_29[0 + 1] = _v4.y;
                            vs4_29[0 + 2] = _v4.z;
                            vs4_29[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 20) + 0);
                            vm4_29[0 + 0] = _v4.x;
                            vm4_29[0 + 1] = _v4.y;
                            vm4_29[0 + 2] = _v4.z;
                            vm4_29[0 + 3] = _v4.w;
                        }
                        tmem_load_4[20] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[20] * inv_sum_0, vs4_29[0], vm4_29[0]) : 0.0f);
                        tmem_load_4[21] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[21] * inv_sum_0, vs4_29[1], vm4_29[1]) : 0.0f);
                        tmem_load_4[22] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[22] * inv_sum_0, vs4_29[2], vm4_29[2]) : 0.0f);
                        tmem_load_4[23] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[23] * inv_sum_0, vs4_29[3], vm4_29[3]) : 0.0f);
                        alignas(8) float vs4_30[4];
                        alignas(8) float vm4_30[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 24) + 0);
                            vs4_30[0 + 0] = _v4.x;
                            vs4_30[0 + 1] = _v4.y;
                            vs4_30[0 + 2] = _v4.z;
                            vs4_30[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 24) + 0);
                            vm4_30[0 + 0] = _v4.x;
                            vm4_30[0 + 1] = _v4.y;
                            vm4_30[0 + 2] = _v4.z;
                            vm4_30[0 + 3] = _v4.w;
                        }
                        tmem_load_4[24] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[24] * inv_sum_0, vs4_30[0], vm4_30[0]) : 0.0f);
                        tmem_load_4[25] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[25] * inv_sum_0, vs4_30[1], vm4_30[1]) : 0.0f);
                        tmem_load_4[26] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[26] * inv_sum_0, vs4_30[2], vm4_30[2]) : 0.0f);
                        tmem_load_4[27] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[27] * inv_sum_0, vs4_30[3], vm4_30[3]) : 0.0f);
                        alignas(8) float vs4_31[4];
                        alignas(8) float vm4_31[4];
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_scale + (chan_base_3 + 28) + 0);
                            vs4_31[0 + 0] = _v4.x;
                            vs4_31[0 + 1] = _v4.y;
                            vs4_31[0 + 2] = _v4.z;
                            vs4_31[0 + 3] = _v4.w;
                        }
                        {
                            float4 _v4 = *reinterpret_cast<const float4*>(v_mean_head + (chan_base_3 + 28) + 0);
                            vm4_31[0 + 0] = _v4.x;
                            vm4_31[0 + 1] = _v4.y;
                            vm4_31[0 + 2] = _v4.z;
                            vm4_31[0 + 3] = _v4.w;
                        }
                        tmem_load_4[28] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[28] * inv_sum_0, vs4_31[0], vm4_31[0]) : 0.0f);
                        tmem_load_4[29] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[29] * inv_sum_0, vs4_31[1], vm4_31[1]) : 0.0f);
                        tmem_load_4[30] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[30] * inv_sum_0, vs4_31[2], vm4_31[2]) : 0.0f);
                        tmem_load_4[31] = ((has_mass_0 == 1) ? __fmaf_rn(tmem_load_4[31] * inv_sum_0, vs4_31[3], vm4_31[3]) : 0.0f);
                        alignas(8) unsigned int tmem_load_bf16_3[16];
                        #pragma unroll
                        for (int _lp = 0; _lp < 16; _lp++) {
                            __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(tmem_load_4[_lp*2 + 0], tmem_load_4[_lp*2+1 + 0]));
                            tmem_load_bf16_3[_lp] = *(uint32_t*)&_bf2;
                        }
                        if (use_direct_0 == 0) {
                            #pragma unroll
                            for (int quad_6 = 0; quad_6 < 4; quad_6++) {
                                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"((smem_o11_addr + (unsigned int)((warp % 4 * 32 + lane) * 128 + (col_5 * 64 + quad_6 * 16) ^ ((warp % 4 * 32 + lane) * 128 + (col_5 * 64 + quad_6 * 16) >> 7 & 7) << 4))), "r"(tmem_load_bf16_3[quad_6 * 4]), "r"(tmem_load_bf16_3[quad_6 * 4 + 1]), "r"(tmem_load_bf16_3[quad_6 * 4 + 2]), "r"(tmem_load_bf16_3[quad_6 * 4 + 3]) : "memory");
                            }
                        } else if (my_row_0 < s_q_1) {
                            int col_off_3 = o_row_off_0 + 64 + col_5 * 32;
                            #pragma unroll
                            for (int quad_7 = 0; quad_7 < 4; quad_7++) {
                                alignas(8) unsigned int q_pack_3[4];
                                q_pack_3[0] = tmem_load_bf16_3[quad_7 * 4];
                                q_pack_3[1] = tmem_load_bf16_3[quad_7 * 4 + 1];
                                q_pack_3[2] = tmem_load_bf16_3[quad_7 * 4 + 2];
                                q_pack_3[3] = tmem_load_bf16_3[quad_7 * 4 + 3];
                                reinterpret_cast<int4*>(O_ptr + (col_off_3 + quad_7 * 8))[0] = reinterpret_cast<int4*>(q_pack_3)[0];
                            }
                        }
                    }
                    if (use_direct_0 == 0) {
                        asm volatile("fence.proxy.async;" ::: "memory");
                    }
                    asm volatile("tcgen05.fence::before_thread_sync;");
                    mbarrier_arrive(epi_full_addr + 24);
                } else if ((int)q_row_1 < s_q_1) {
                    int batch0 = (int)bh_q_1 / num_q_heads;
                    int h_q0 = (int)bh_q_1 % num_q_heads;
                    alignas(8) unsigned int zero_pack[4];
                    zero_pack[0] = 0;
                    zero_pack[1] = 0;
                    zero_pack[2] = 0;
                    zero_pack[3] = 0;
                    int z_row_0 = (int)q_row_1 + (int)(warp % 4 * 32 + lane);
                    if (z_row_0 < s_q_1) {
                        int z_off_0 = ((is_varlen != 0) ? (q_start_1 + z_row_0) * o_stride_s : batch0 * o_stride_b + z_row_0 * o_stride_s) + h_q0 * o_stride_h;
                        reinterpret_cast<int4*>(O_ptr + z_off_0)[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 8))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 16))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 24))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 32))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 40))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 48))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 56))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 64))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 72))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 80))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 88))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 96))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 104))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 112))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_0 + 120))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                    }
                    int z_row_1 = (int)q_row_1 + 128 + (int)(warp % 4 * 32 + lane);
                    if (z_row_1 < s_q_1) {
                        int z_off_1 = ((is_varlen != 0) ? (q_start_1 + z_row_1) * o_stride_s : batch0 * o_stride_b + z_row_1 * o_stride_s) + h_q0 * o_stride_h;
                        reinterpret_cast<int4*>(O_ptr + z_off_1)[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 8))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 16))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 24))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 32))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 40))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 48))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 56))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 64))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 72))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 80))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 88))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 96))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 104))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 112))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                        reinterpret_cast<int4*>(O_ptr + (z_off_1 + 120))[0] = reinterpret_cast<int4*>(zero_pack)[0];
                    }
                }
                mbarrier_wait(clc_full_addr, _phase_clc_full_1);
                uint32_t valid_1 = 0;
                uint32_t ctaid_x_1;
                uint32_t ctaid_y_1;
                uint32_t ctaid_z_1;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.acquire.cta.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_r;\n\t"
                    "}\n"
                    : "=r"(ctaid_x_1), "=r"(ctaid_y_1), "=r"(ctaid_z_1), "=r"(valid_1)
                    : "r"(clc_payload_addr + 0 * 16 + 0 * 16)
                    : "memory");
                if (valid_1 == 0) {
                    break;
                }
                work_1 = ctaid_x_1;
                _phase_clc_full_1 ^= 1;
            }
        }
    }
    // ---- Role: mma ----
    if (warp == 12) {
        { // mma_main
            unsigned int work_2 = blockIdx.x;
            unsigned int kv_stage = 0;
            unsigned int v_stage = 0;
            unsigned int _phase_score_reuse_0 = 1;
            unsigned int _phase_k_full = 0;
            unsigned int _phase_q_full_0 = 0;
            unsigned int _phase_score_reuse_1 = 1;
            unsigned int _phase_q_full_1 = 0;
            unsigned int _phase_v_full = 0;
            unsigned int _phase_p_full_0 = 0;
            unsigned int _phase_p_full_2_0 = 0;
            unsigned int _phase_p_full_1 = 0;
            unsigned int _phase_p_full_2_1 = 0;
            unsigned int _phase_clc_full_2 = 0;
            #pragma unroll 1
            for (unsigned int work_iter_2 = 0; work_iter_2 < num_work; work_iter_2++) {
                unsigned int q_tiles_2 = ((seqlen_q > 0) ? (unsigned int)((seqlen_q + 255) / 256) : 1);
                unsigned int q_tile_2 = work_2 % q_tiles_2;
                unsigned int bh_q_2 = work_2 / q_tiles_2;
                int batch_2 = (int)bh_q_2 / num_q_heads;
                int h_q_2 = (int)bh_q_2 % num_q_heads;
                int group_2 = num_q_heads / num_kv_heads;
                unsigned int bh_kv_2 = (unsigned int)(batch_2 * num_kv_heads + h_q_2 / group_2);
                int q_start_2 = ((is_varlen != 0) ? cu_seqlens_q[batch_2] : 0);
                int s_q_2 = ((is_varlen != 0) ? cu_seqlens_q[batch_2 + 1] - q_start_2 : seqlen_q);
                int s_kv_2 = ((is_varlen != 0) ? cu_seqlens_kv[batch_2 + 1] - cu_seqlens_kv[batch_2] : seqlen_kv);
                unsigned int q_row_2 = q_tile_2 * 256;
                unsigned int count_2 = 0;
                if ((int)q_row_2 < s_q_2 && s_kv_2 > 0) {
                    if (is_causal != 0) {
                        int q_end_2 = (((int)q_row_2 + 256 < s_q_2) ? (int)q_row_2 + 256 : s_q_2);
                        int max_k_2 = q_end_2 + (s_kv_2 - s_q_2);
                        if (max_k_2 > s_kv_2) {
                            max_k_2 = s_kv_2;
                        }
                        count_2 = ((max_k_2 > 0) ? (unsigned int)((max_k_2 + 127) / 128) : 0);
                    } else {
                        count_2 = (unsigned int)((s_kv_2 + 127) / 128);
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(clc_empty_addr);
                }
                if (count_2 > 0) {
                    mbarrier_wait(score_reuse_addr, _phase_score_reuse_0);
                    _phase_score_reuse_0 ^= 1;
                    mbarrier_wait(k_full_addr + (kv_stage) * 8, _phase_k_full);
                    mbarrier_wait(q_full_addr, _phase_q_full_0);
                    _phase_q_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int a_lo = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (0) * 1024);
                    int b_lo = make_warp_uniform((((smem_k_addr) >> 4) & 0x3FFF) + (kv_stage) * 1024);
                    {
                        uint64_t _mma_ss_a_desc_0 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(a_lo);
                        uint64_t _mma_ss_b_desc_0 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(b_lo);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_0, _mma_ss_b_desc_0, 136314896, 0);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_0, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_0, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_0, _mma_ss_b_desc_0, 136314896, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_0, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_0, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_0, _mma_ss_b_desc_0, 136314896, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_0, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_0, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_0, _mma_ss_b_desc_0, 136314896, 1);
                        }
                    }
                    int ac_lo = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (0) * 512);
                    int bc_lo = make_warp_uniform((((smem_kc_addr) >> 4) & 0x3FFF) + (kv_stage) * 512);
                    {
                        uint64_t _mma_ss_a_desc_1 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(ac_lo);
                        uint64_t _mma_ss_b_desc_1 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(bc_lo);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_1, _mma_ss_b_desc_1, 136314896, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_1, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_1, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_1, _mma_ss_b_desc_1, 136314896, 1);
                        }
                    }
                    elect_commit(s_full_addr);
                    mbarrier_wait(score_reuse_addr + 8, _phase_score_reuse_1);
                    _phase_score_reuse_1 ^= 1;
                    mbarrier_wait(q_full_addr + 8, _phase_q_full_1);
                    _phase_q_full_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int a_lo_0 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (1) * 1024);
                    int b_lo_0 = make_warp_uniform((((smem_k_addr) >> 4) & 0x3FFF) + (kv_stage) * 1024);
                    {
                        uint64_t _mma_ss_a_desc_2 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(a_lo_0);
                        uint64_t _mma_ss_b_desc_2 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(b_lo_0);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 136314896, 0);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_2, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 136314896, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_2, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 136314896, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_2, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_2, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_2, _mma_ss_b_desc_2, 136314896, 1);
                        }
                    }
                    int ac_lo_0 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (1) * 512);
                    int bc_lo_0 = make_warp_uniform((((smem_kc_addr) >> 4) & 0x3FFF) + (kv_stage) * 512);
                    {
                        uint64_t _mma_ss_a_desc_3 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(ac_lo_0);
                        uint64_t _mma_ss_b_desc_3 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(bc_lo_0);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 136314896, 1);
                        }
                        incr_smem_desc_lo(_mma_ss_a_desc_3, 2U);
                        incr_smem_desc_lo(_mma_ss_b_desc_3, 2U);
                        if (elect_sync()) {
                            tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_3, _mma_ss_b_desc_3, 136314896, 1);
                        }
                    }
                    elect_commit(k_empty_addr + (kv_stage) * 8);
                    elect_commit(s_full_addr + 8);
                    kv_stage += 1;
                    if (kv_stage == 2) { kv_stage = 0; _phase_k_full ^= 1; }
                    #pragma unroll 1
                    for (unsigned int n_block_3 = 1; n_block_3 < count_2; n_block_3++) {
                        int first_pv = ((n_block_3 == 1) ? 1 : 0);
                        mbarrier_wait(v_full_addr + (v_stage) * 8, _phase_v_full);
                        mbarrier_wait(p_full_addr, _phase_p_full_0);
                        _phase_p_full_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int bv_a = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(bv_a), "r"(tmem_probs_0 + 0), "r"(((first_pv) ? 0 : 1)) : "memory");
                        mbarrier_wait(p_full_2_addr, _phase_p_full_2_0);
                        _phase_p_full_2_0 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int bv_b = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "add.u32 ta, %2, 16;\n\t"
                    "add.u32 blo, %1, 512;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(bv_b), "r"(tmem_probs_0 + 0), "r"(1) : "memory");
                        elect_commit(o_full_addr);
                        mbarrier_wait(k_full_addr + (kv_stage) * 8, _phase_k_full);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int a_lo_1 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (0) * 1024);
                        int b_lo_1 = make_warp_uniform((((smem_k_addr) >> 4) & 0x3FFF) + (kv_stage) * 1024);
                        {
                            uint64_t _mma_ss_a_desc_4 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(a_lo_1);
                            uint64_t _mma_ss_b_desc_4 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(b_lo_1);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_4, _mma_ss_b_desc_4, 136314896, 0);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_4, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_4, _mma_ss_b_desc_4, 136314896, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_4, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_4, _mma_ss_b_desc_4, 136314896, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_4, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_4, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_4, _mma_ss_b_desc_4, 136314896, 1);
                            }
                        }
                        int ac_lo_1 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (0) * 512);
                        int bc_lo_1 = make_warp_uniform((((smem_kc_addr) >> 4) & 0x3FFF) + (kv_stage) * 512);
                        {
                            uint64_t _mma_ss_a_desc_5 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(ac_lo_1);
                            uint64_t _mma_ss_b_desc_5 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(bc_lo_1);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_5, _mma_ss_b_desc_5, 136314896, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_5, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_5, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4(tmem_scores, _mma_ss_a_desc_5, _mma_ss_b_desc_5, 136314896, 1);
                            }
                        }
                        elect_commit(s_full_addr);
                        mbarrier_wait(p_full_addr + 8, _phase_p_full_1);
                        _phase_p_full_1 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int bv_a_0 = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(bv_a_0), "r"(tmem_probs_1 + 0), "r"(((first_pv) ? 0 : 1)) : "memory");
                        mbarrier_wait(p_full_2_addr + 8, _phase_p_full_2_1);
                        _phase_p_full_2_1 ^= 1;
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        int bv_b_0 = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "add.u32 ta, %2, 16;\n\t"
                    "add.u32 blo, %1, 512;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(bv_b_0), "r"(tmem_probs_1 + 0), "r"(1) : "memory");
                        elect_commit(o_full_addr + 8);
                        elect_commit(v_empty_addr + (v_stage) * 8);
                        int a_lo_2 = make_warp_uniform((((smem_q_addr) >> 4) & 0x3FFF) + (1) * 1024);
                        int b_lo_2 = make_warp_uniform((((smem_k_addr) >> 4) & 0x3FFF) + (kv_stage) * 1024);
                        {
                            uint64_t _mma_ss_a_desc_6 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(a_lo_2);
                            uint64_t _mma_ss_b_desc_6 = (static_cast<uint64_t>(0x40004040U) << 32) | static_cast<uint32_t>(b_lo_2);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 136314896, 0);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_6, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_6, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 136314896, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_6, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_6, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 136314896, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_6, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_6, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_6, _mma_ss_b_desc_6, 136314896, 1);
                            }
                        }
                        int ac_lo_2 = make_warp_uniform((((smem_qc_addr) >> 4) & 0x3FFF) + (1) * 512);
                        int bc_lo_2 = make_warp_uniform((((smem_kc_addr) >> 4) & 0x3FFF) + (kv_stage) * 512);
                        {
                            uint64_t _mma_ss_a_desc_7 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(ac_lo_2);
                            uint64_t _mma_ss_b_desc_7 = (static_cast<uint64_t>(0x80004020U) << 32) | static_cast<uint32_t>(bc_lo_2);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_7, _mma_ss_b_desc_7, 136314896, 1);
                            }
                            incr_smem_desc_lo(_mma_ss_a_desc_7, 2U);
                            incr_smem_desc_lo(_mma_ss_b_desc_7, 2U);
                            if (elect_sync()) {
                                tcgen05_mma_f8f6f4((tmem_scores + (128)), _mma_ss_a_desc_7, _mma_ss_b_desc_7, 136314896, 1);
                            }
                        }
                        elect_commit(k_empty_addr + (kv_stage) * 8);
                        elect_commit(s_full_addr + 8);
                        v_stage += 1;
                        if (v_stage == 2) { v_stage = 0; _phase_v_full ^= 1; }
                        kv_stage += 1;
                        if (kv_stage == 2) { kv_stage = 0; _phase_k_full ^= 1; }
                    }
                    elect_commit(q_empty_addr + 8);
                    elect_commit(q_empty_addr);
                    int last_pv = ((count_2 == 1) ? 1 : 0);
                    mbarrier_wait(v_full_addr + (v_stage) * 8, _phase_v_full);
                    mbarrier_wait(p_full_addr, _phase_p_full_0);
                    _phase_p_full_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int bv_a_1 = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(bv_a_1), "r"(tmem_probs_0 + 0), "r"(((last_pv) ? 0 : 1)) : "memory");
                    mbarrier_wait(p_full_2_addr, _phase_p_full_2_0);
                    _phase_p_full_2_0 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int bv_b_1 = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "add.u32 ta, %2, 16;\n\t"
                    "add.u32 blo, %1, 512;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_0), "r"(bv_b_1), "r"(tmem_probs_0 + 0), "r"(1) : "memory");
                    elect_commit(o_full_addr);
                    mbarrier_wait(p_full_addr + 8, _phase_p_full_1);
                    _phase_p_full_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int bv_a_1_1 = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "mov.b32 ta, %2;\n\t"
                    "mov.b32 blo, %1;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(bv_a_1_1), "r"(tmem_probs_1 + 0), "r"(((last_pv) ? 0 : 1)) : "memory");
                    mbarrier_wait(p_full_2_addr + 8, _phase_p_full_2_1);
                    _phase_p_full_2_1 ^= 1;
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    int bv_b_1_1 = make_warp_uniform(((((smem_v_addr) >> 4) & 0x3FFF) | 0x4000000) + (v_stage) * 1024);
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
                    "mov.b32 id, 136380432;\n\t"
                    "add.u32 ta, %2, 16;\n\t"
                    "add.u32 blo, %1, 512;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p0;\n\t"
                    "add.u32 ta, ta, 8;\n\t"
                    "add.u32 blo, blo, 256;\n\t"
                    "mov.b64 db, {blo, dhi};\n\t"
                    "@leader tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [ta], db, id, p1;\n\t"
                    "}\n"
                    :: "r"(tmem_output_1), "r"(bv_b_1_1), "r"(tmem_probs_1 + 0), "r"(1) : "memory");
                    elect_commit(o_full_addr + 8);
                    elect_commit(v_empty_addr + (v_stage) * 8);
                    v_stage += 1;
                    if (v_stage == 2) { v_stage = 0; _phase_v_full ^= 1; }
                }
                mbarrier_wait(clc_full_addr, _phase_clc_full_2);
                uint32_t valid_2 = 0;
                uint32_t ctaid_x_2;
                uint32_t ctaid_y_2;
                uint32_t ctaid_z_2;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.acquire.cta.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_r;\n\t"
                    "}\n"
                    : "=r"(ctaid_x_2), "=r"(ctaid_y_2), "=r"(ctaid_z_2), "=r"(valid_2)
                    : "r"(clc_payload_addr + 0 * 16 + 0 * 16)
                    : "memory");
                if (valid_2 == 0) {
                    break;
                }
                work_2 = ctaid_x_2;
                _phase_clc_full_2 ^= 1;
            }
        }
    }
    // ---- Role: load ----
    if (warp == 13) {
        { // load_main
            unsigned int work_3 = blockIdx.x;
            unsigned int load_stage = 0;
            unsigned int _phase_q_empty_0 = 1;
            unsigned int _phase_k_empty = 1;
            unsigned int _phase_q_empty_1 = 1;
            unsigned int _phase_clc_full_3 = 0;
            #pragma unroll 1
            for (unsigned int work_iter_3 = 0; work_iter_3 < num_work; work_iter_3++) {
                unsigned int q_tiles_3 = ((seqlen_q > 0) ? (unsigned int)((seqlen_q + 255) / 256) : 1);
                unsigned int q_tile_3 = work_3 % q_tiles_3;
                unsigned int bh_q_3 = work_3 / q_tiles_3;
                int batch_3 = (int)bh_q_3 / num_q_heads;
                int h_q_3 = (int)bh_q_3 % num_q_heads;
                int group_3 = num_q_heads / num_kv_heads;
                unsigned int bh_kv_3 = (unsigned int)(batch_3 * num_kv_heads + h_q_3 / group_3);
                int q_start_3 = ((is_varlen != 0) ? cu_seqlens_q[batch_3] : 0);
                int s_q_3 = ((is_varlen != 0) ? cu_seqlens_q[batch_3 + 1] - q_start_3 : seqlen_q);
                int s_kv_3 = ((is_varlen != 0) ? cu_seqlens_kv[batch_3 + 1] - cu_seqlens_kv[batch_3] : seqlen_kv);
                unsigned int q_row_3 = q_tile_3 * 256;
                unsigned int count_3 = 0;
                if ((int)q_row_3 < s_q_3 && s_kv_3 > 0) {
                    if (is_causal != 0) {
                        int q_end_3 = (((int)q_row_3 + 256 < s_q_3) ? (int)q_row_3 + 256 : s_q_3);
                        int max_k_3 = q_end_3 + (s_kv_3 - s_q_3);
                        if (max_k_3 > s_kv_3) {
                            max_k_3 = s_kv_3;
                        }
                        count_3 = ((max_k_3 > 0) ? (unsigned int)((max_k_3 + 127) / 128) : 0);
                    } else {
                        count_3 = (unsigned int)((s_kv_3 + 127) / 128);
                    }
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(clc_empty_addr);
                }
                if (count_3 > 0) {
                    int q_row1 = (int)q_row_3 + 128;
                    mbarrier_wait(q_empty_addr, _phase_q_empty_0);
                    _phase_q_empty_0 ^= 1;
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(q_full_addr, 24576);
                        tma_3d_gmem2smem(smem_q_addr + 0, (&Q8), 0, (int)q_row_3, bh_q_3, q_full_addr);
                        tma_3d_gmem2smem(smem_qc_addr + 0, (&QC8), 0, (int)q_row_3, bh_q_3, q_full_addr);
                    }
                    mbarrier_wait(k_empty_addr + (load_stage) * 8, _phase_k_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(k_full_addr + (load_stage) * 8, 24576);
                        tma_3d_gmem2smem(smem_k_addr + load_stage * 16384, (&K8), 0, 0, bh_kv_3, k_full_addr + (load_stage) * 8);
                        tma_3d_gmem2smem(smem_kc_addr + load_stage * 8192, (&KC8), 0, 0, bh_kv_3, k_full_addr + (load_stage) * 8);
                    }
                    mbarrier_wait(q_empty_addr + 8, _phase_q_empty_1);
                    _phase_q_empty_1 ^= 1;
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(q_full_addr + 8, 24576);
                        tma_3d_gmem2smem(smem_q_addr + 16384, (&Q8), 0, q_row1, bh_q_3, q_full_addr + 8);
                        tma_3d_gmem2smem(smem_qc_addr + 8192, (&QC8), 0, q_row1, bh_q_3, q_full_addr + 8);
                    }
                    mbarrier_wait(v_empty_addr + (load_stage) * 8, _phase_k_empty);
                    if (elect_sync()) {
                        mbarrier_arrive_expect_tx(v_full_addr + (load_stage) * 8, 16384);
                        tma_3d_gmem2smem(smem_v_addr + load_stage * 16384, (&V8), 0, 0, bh_kv_3, v_full_addr + (load_stage) * 8);
                    }
                    load_stage += 1;
                    if (load_stage == 2) { load_stage = 0; _phase_k_empty ^= 1; }
                    #pragma unroll 1
                    for (unsigned int n_block_4 = 1; n_block_4 < count_3; n_block_4++) {
                        int kv_row = (int)(n_block_4 * 128);
                        mbarrier_wait(k_empty_addr + (load_stage) * 8, _phase_k_empty);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(k_full_addr + (load_stage) * 8, 24576);
                            tma_3d_gmem2smem(smem_k_addr + load_stage * 16384, (&K8), 0, kv_row, bh_kv_3, k_full_addr + (load_stage) * 8);
                            tma_3d_gmem2smem(smem_kc_addr + load_stage * 8192, (&KC8), 0, kv_row, bh_kv_3, k_full_addr + (load_stage) * 8);
                        }
                        mbarrier_wait(v_empty_addr + (load_stage) * 8, _phase_k_empty);
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(v_full_addr + (load_stage) * 8, 16384);
                            tma_3d_gmem2smem(smem_v_addr + load_stage * 16384, (&V8), 0, kv_row, bh_kv_3, v_full_addr + (load_stage) * 8);
                        }
                        load_stage += 1;
                        if (load_stage == 2) { load_stage = 0; _phase_k_empty ^= 1; }
                    }
                }
                mbarrier_wait(clc_full_addr, _phase_clc_full_3);
                uint32_t valid_3 = 0;
                uint32_t ctaid_x_3;
                uint32_t ctaid_y_3;
                uint32_t ctaid_z_3;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.acquire.cta.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_r;\n\t"
                    "}\n"
                    : "=r"(ctaid_x_3), "=r"(ctaid_y_3), "=r"(ctaid_z_3), "=r"(valid_3)
                    : "r"(clc_payload_addr + 0 * 16 + 0 * 16)
                    : "memory");
                if (valid_3 == 0) {
                    break;
                }
                work_3 = ctaid_x_3;
                _phase_clc_full_3 ^= 1;
            }
        }
    }
    // ---- Role: epilogue ----
    if (warp == 14) {
        { // epilogue_main
            unsigned int work_4 = blockIdx.x;
            unsigned int _phase_epi_full_0 = 0;
            unsigned int _phase_epi_full_1 = 0;
            unsigned int _phase_epi_full_2 = 0;
            unsigned int _phase_epi_full_3 = 0;
            unsigned int _phase_clc_full_4 = 0;
            #pragma unroll 1
            for (unsigned int work_iter_4 = 0; work_iter_4 < num_work; work_iter_4++) {
                unsigned int q_tiles_4 = ((seqlen_q > 0) ? (unsigned int)((seqlen_q + 255) / 256) : 1);
                unsigned int q_tile_4 = work_4 % q_tiles_4;
                unsigned int bh_q_4 = work_4 / q_tiles_4;
                int batch_4 = (int)bh_q_4 / num_q_heads;
                int h_q_4 = (int)bh_q_4 % num_q_heads;
                int group_4 = num_q_heads / num_kv_heads;
                unsigned int bh_kv_4 = (unsigned int)(batch_4 * num_kv_heads + h_q_4 / group_4);
                int q_start_4 = ((is_varlen != 0) ? cu_seqlens_q[batch_4] : 0);
                int s_q_4 = ((is_varlen != 0) ? cu_seqlens_q[batch_4 + 1] - q_start_4 : seqlen_q);
                int s_kv_4 = ((is_varlen != 0) ? cu_seqlens_kv[batch_4 + 1] - cu_seqlens_kv[batch_4] : seqlen_kv);
                unsigned int q_row_4 = q_tile_4 * 256;
                unsigned int count_4 = 0;
                if ((int)q_row_4 < s_q_4 && s_kv_4 > 0) {
                    if (is_causal != 0) {
                        int q_end_4 = (((int)q_row_4 + 256 < s_q_4) ? (int)q_row_4 + 256 : s_q_4);
                        int max_k_4 = q_end_4 + (s_kv_4 - s_q_4);
                        if (max_k_4 > s_kv_4) {
                            max_k_4 = s_kv_4;
                        }
                        count_4 = ((max_k_4 > 0) ? (unsigned int)((max_k_4 + 127) / 128) : 0);
                    } else {
                        count_4 = (unsigned int)((s_kv_4 + 127) / 128);
                    }
                }
                __syncwarp();
                if (elect_sync()) {
                    mbarrier_arrive(clc_empty_addr);
                }
                if (count_4 > 0) {
                    int out_row0 = (int)q_row_4;
                    int out_row1 = out_row0 + 128;
                    int head_id = (int)bh_q_4 % num_q_heads;
                    int batch_id = ((is_varlen != 0) ? 0 : (int)bh_q_4 / num_q_heads);
                    int dir0 = ((is_varlen != 0 && out_row0 + 128 > s_q_4) ? 1 : 0);
                    int dir1 = ((is_varlen != 0 && out_row1 + 128 > s_q_4) ? 1 : 0);
                    int tma_row0 = ((is_varlen != 0) ? q_start_4 + out_row0 : out_row0);
                    int tma_row1 = ((is_varlen != 0) ? q_start_4 + out_row1 : out_row1);
                    mbarrier_wait(epi_full_addr, _phase_epi_full_0);
                    _phase_epi_full_0 ^= 1;
                    if (dir0 == 0) {
                        if (elect_sync()) {
                            tma_store_4d((&O), 0, tma_row0, head_id, batch_id, smem_o00_addr);
                        }
                    }
                    mbarrier_wait(epi_full_addr + 8, _phase_epi_full_1);
                    _phase_epi_full_1 ^= 1;
                    if (dir0 == 0) {
                        if (elect_sync()) {
                            tma_store_4d((&O), 64, tma_row0, head_id, batch_id, smem_o01_addr);
                        }
                    }
                    if (dir0 == 0) {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    mbarrier_wait(epi_full_addr + 16, _phase_epi_full_2);
                    _phase_epi_full_2 ^= 1;
                    if (dir1 == 0) {
                        if (elect_sync()) {
                            tma_store_4d((&O), 0, tma_row1, head_id, batch_id, smem_o10_addr);
                        }
                    }
                    mbarrier_wait(epi_full_addr + 24, _phase_epi_full_3);
                    _phase_epi_full_3 ^= 1;
                    if (dir1 == 0) {
                        if (elect_sync()) {
                            tma_store_4d((&O), 64, tma_row1, head_id, batch_id, smem_o11_addr);
                        }
                    }
                    if (dir1 == 0) {
                        asm volatile("cp.async.bulk.commit_group;");
                    }
                    if (dir0 == 0 && dir1 == 0) {
                        asm volatile("cp.async.bulk.wait_group.read 1;");
                    } else {
                        asm volatile("cp.async.bulk.wait_group.read 0;");
                    }
                    mbarrier_arrive(epi_empty_addr);
                    asm volatile("cp.async.bulk.wait_group.read 0;");
                    mbarrier_arrive(epi_empty_addr + 8);
                }
                mbarrier_wait(clc_full_addr, _phase_clc_full_4);
                uint32_t valid_4 = 0;
                uint32_t ctaid_x_4;
                uint32_t ctaid_y_4;
                uint32_t ctaid_z_4;
                asm volatile(
                    "{\n\t"
                    ".reg .pred p1;\n\t"
                    ".reg .b128 clc_r;\n\t"
                    "ld.acquire.cta.shared.b128 clc_r, [%4];\n\t"
                    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                    "selp.u32 %3, 1, 0, p1;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_r;\n\t"
                    "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_r;\n\t"
                    "}\n"
                    : "=r"(ctaid_x_4), "=r"(ctaid_y_4), "=r"(ctaid_z_4), "=r"(valid_4)
                    : "r"(clc_payload_addr + 0 * 16 + 0 * 16)
                    : "memory");
                if (valid_4 == 0) {
                    break;
                }
                work_4 = ctaid_x_4;
                _phase_clc_full_4 ^= 1;
            }
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
    }
    // ---- Role: scheduler ----
    if (warp == 15) {
        { // scheduler_main
            unsigned int _phase_clc_empty = 0;
            if (elect_sync()) {
                #pragma unroll 1
                for (unsigned int work_iter_5 = 0; work_iter_5 < num_work; work_iter_5++) {
                    mbarrier_wait(clc_empty_addr, _phase_clc_empty);
                    asm volatile(
                        "fence.proxy.async.shared::cta;\n\t"
                        "clusterlaunchcontrol.try_cancel.async.shared::cta"
                            ".mbarrier::complete_tx::bytes.b128"
                            " [%0], [%1];"
                        :: "r"(clc_payload_addr + 0 * 16 + 0 * 16), "r"(clc_full_addr + 0 * 8)
                        : "memory");
                    mbarrier_arrive_expect_tx(clc_full_addr, 16);
                    mbarrier_wait(clc_full_addr, _phase_clc_empty);
                    uint32_t valid_5 = 0;
                    uint32_t ctaid_x_5;
                    uint32_t ctaid_y_5;
                    uint32_t ctaid_z_5;
                    asm volatile(
                        "{\n\t"
                        ".reg .pred p1;\n\t"
                        ".reg .b128 clc_r;\n\t"
                        "ld.acquire.cta.shared.b128 clc_r, [%4];\n\t"
                        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p1, clc_r;\n\t"
                        "selp.u32 %3, 1, 0, p1;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_r;\n\t"
                        "@p1 clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_r;\n\t"
                        "}\n"
                        : "=r"(ctaid_x_5), "=r"(ctaid_y_5), "=r"(ctaid_z_5), "=r"(valid_5)
                        : "r"(clc_payload_addr + 0 * 16 + 0 * 16)
                        : "memory");
                    if (valid_5 == 0) {
                        break;
                    }
                    _phase_clc_empty ^= 1;
                }
            }
        }
    }

    // Cleanup
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads(); // barrier before TMEM dealloc

    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem_addr_storage[0]), "r"(512));
    }
}

} // extern "C"
