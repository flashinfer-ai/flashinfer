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




union MmaSmemDesc {
    uint64_t u64;
    uint32_t u32[2];
};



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


__device__ __forceinline__ float approx_exp2_noftz(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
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


// ex2_emulation_f32x2 defined in softmax_frag_exp2_cast helper (or standalone)




__device__ __forceinline__ void tma_2d_gmem2smem_cta2(
    int dst, const void *tmap_ptr, int x, int y, int mbar_addr) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tmap_ptr), "r"(x), "r"(y),
           "r"(mbar_addr) : "memory");
}



__device__ __forceinline__ void tma_gather4_gmem2smem_cta2(
    int dst, const void *tmap_ptr,
    int col_idx, int row0, int row1, int row2, int row3,
    int mbar_addr) {
    // CTA-pair gather4 in the .shared::cluster window: its barrier may be the
    // pair leader's, and the PTX ISA (cp.async.bulk.tensor) leaves a
    // .shared::cta destination with another CTA's barrier undefined. The
    // executing CTA's shared::cta address is its shared::cluster address.
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile::gather4"
        ".mbarrier::complete_tx::bytes.cta_group::2"
        " [%0], [%1, {%2, %3, %4, %5, %6}], [%7];"
        :: "r"(dst), "l"(tmap_ptr), "r"(col_idx),
           "r"(row0), "r"(row1), "r"(row2), "r"(row3),
           "r"(mbar_addr) : "memory");
}



__device__ __forceinline__ void tcgen05_commit_cg2_multicast_leader(
    int mbar_addr, uint16_t cta_mask, uint32_t leader) {
    asm volatile(
        "{\n\t"
        ".reg .pred leader;\n\t"
        "setp.ne.b32 leader, %2, 0;\n\t"
        "@leader tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n\t"
        "}\n"
        :: "r"(mbar_addr), "h"(cta_mask), "r"(leader) : "memory");
}

extern "C" {

__global__ __launch_bounds__(512, LAUNCH_MIN_BLOCKS) __cluster_dims__(4,1,1) void
kernel_cake_rubin_dsv32_sparse_mla_decode_23e321cd31c61495bbef(const __grid_constant__ CUtensorMap tmap_q, const __grid_constant__ CUtensorMap tmap_kv, __nv_bfloat16* __restrict__ O, __nv_bfloat16* __restrict__ partial_O, float* __restrict__ partial_lse, int* __restrict__ indices, int* __restrict__ seq_lens_kv, float scale_log2, int topk, int index_stride, int seq_q, int num_splits, int num_whole)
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
    #define k_full_addr (mbar_base + 8)
    #define k_empty_addr (mbar_base + 24)
    #define v_full_addr (mbar_base + 40)
    #define v_empty_addr (mbar_base + 56)
    #define index_full_addr (mbar_base + 72)
    #define index_empty_addr (mbar_base + 136)
    #define s_full_addr (mbar_base + 200)
    #define s_empty_addr (mbar_base + 216)
    #define p_full_addr (mbar_base + 232)
    #define p_empty_addr (mbar_base + 248)
    #define scale_full_addr (mbar_base + 264)
    #define o_full_addr (mbar_base + 280)
    #define o_ready_addr (mbar_base + 296)
    #define sum_full_addr (mbar_base + 312)
    #define red_full_addr (mbar_base + 320)
    #define ring_free_addr (mbar_base + 328)

    const int bid = blockIdx.x;
    const int num_bids = gridDim.x;
    const unsigned int clusters_x = gridDim.x / 4;
    const unsigned int cluster_id = ((blockIdx.z * gridDim.y + blockIdx.y) * clusters_x) + blockIdx.x / 4;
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
    uint8_t* smem_p = reinterpret_cast<uint8_t*>(smem_raw + 189440);
    const int smem_p_addr = smem + 189440;
    int* smem_index = reinterpret_cast<int*>(smem_raw + 205824);
    const int smem_index_addr = smem + 205824;
    float* smem_red = reinterpret_cast<float*>(smem_raw + 209920);
    const int smem_red_addr = smem + 209920;
    float* smem_scale = reinterpret_cast<float*>(smem_raw + 210944);
    const int smem_scale_addr = smem + 210944;
    float* smem_sum = reinterpret_cast<float*>(smem_raw + 211968);
    const int smem_sum_addr = smem + 211968;
    float* smem_max = reinterpret_cast<float*>(smem_raw + 212480);
    const int smem_max_addr = smem + 212480;
    __nv_bfloat16* recv_o = reinterpret_cast<__nv_bfloat16*>(smem_raw + 41984);
    const int recv_o_addr = smem + 41984;
    float* recv_l = reinterpret_cast<float*>(smem_raw + 107520);
    const int recv_l_addr = smem + 107520;

    // Mbarrier init (42 barriers at smem_raw[0..336))

    if (warp == 0) {
        uint32_t leader = elect_sync();
        if (leader) {
            // q_full: 1 barriers, init_count=1
            mbarrier_init(smem + 0, 1);
            // k_full: 2 barriers, init_count=1
            mbarrier_init(smem + 8, 1);
            mbarrier_init(smem + 16, 1);
            // k_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 24, 1);
            mbarrier_init(smem + 32, 1);
            // v_full: 2 barriers, init_count=1
            mbarrier_init(smem + 40, 1);
            mbarrier_init(smem + 48, 1);
            // v_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 56, 1);
            mbarrier_init(smem + 64, 1);
            // index_full: 8 barriers, init_count=32
            mbarrier_init(smem + 72, 32);
            mbarrier_init(smem + 80, 32);
            mbarrier_init(smem + 88, 32);
            mbarrier_init(smem + 96, 32);
            mbarrier_init(smem + 104, 32);
            mbarrier_init(smem + 112, 32);
            mbarrier_init(smem + 120, 32);
            mbarrier_init(smem + 128, 32);
            // index_empty: 8 barriers, init_count=128
            mbarrier_init(smem + 136, 128);
            mbarrier_init(smem + 144, 128);
            mbarrier_init(smem + 152, 128);
            mbarrier_init(smem + 160, 128);
            mbarrier_init(smem + 168, 128);
            mbarrier_init(smem + 176, 128);
            mbarrier_init(smem + 184, 128);
            mbarrier_init(smem + 192, 128);
            // s_full: 2 barriers, init_count=1
            mbarrier_init(smem + 200, 1);
            mbarrier_init(smem + 208, 1);
            // s_empty: 2 barriers, init_count=256
            mbarrier_init(smem + 216, 256);
            mbarrier_init(smem + 224, 256);
            // p_full: 2 barriers, init_count=256
            mbarrier_init(smem + 232, 256);
            mbarrier_init(smem + 240, 256);
            // p_empty: 2 barriers, init_count=1
            mbarrier_init(smem + 248, 1);
            mbarrier_init(smem + 256, 1);
            // scale_full: 2 barriers, init_count=128
            mbarrier_init(smem + 264, 128);
            mbarrier_init(smem + 272, 128);
            // o_full: 2 barriers, init_count=1
            mbarrier_init(smem + 280, 1);
            mbarrier_init(smem + 288, 1);
            // o_ready: 2 barriers, init_count=256
            mbarrier_init(smem + 296, 256);
            mbarrier_init(smem + 304, 256);
            // sum_full: 1 barriers, init_count=128
            mbarrier_init(smem + 312, 128);
            // red_full: 1 barriers, init_count=1
            mbarrier_init(smem + 320, 1);
            // ring_free: 1 barriers, init_count=2
            mbarrier_init(smem + 328, 2);
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }

    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // TMEM alloc (512 columns, 512 used)
    volatile int* tmem_addr_storage = (volatile int*)(smem_raw + 336);
    if (warp == 0) {
        int _tmem_hold = smem + 336;
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(_tmem_hold), "r"(512) : "memory");
        __syncwarp();
    }

    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    const unsigned int taddr = tmem_addr_storage[0];
    const unsigned int tmem = taddr;

    // Kernel post-init ops
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (warp >= 8 && warp <= 11) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    }

    // ---- Role: softmax_wg ----
    if (warp <= 3) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
        { // softmax_wg_main
            const int lane_row = warp % 4 * 32 + lane;
            const int head_row = lane_row % 64;
            const int token_half = lane_row / 64;
            const int tmem_lanes = warp % 4 * 32 << 16;
            int item = blockIdx.x / 2;
            int piece_item = ((item - num_whole) > (0) ? (item - num_whole) : (0));
            int token = ((item < num_whole) ? item : num_whole + piece_item / num_splits);
            int split = ((item < num_whole) ? -1 : piece_item % num_splits);
            int topk_tiles = (topk + 127) / 128;
            int steps = ((item < num_whole) ? topk_tiles : (topk_tiles + num_splits - 1) / num_splits);
            int _max_0 = ((split) > (0) ? (split) : (0));
            int tile0 = _max_0 * steps;
            int request = token / seq_q;
            int _min_1 = ((seq_lens_kv[request] - (seq_q - 1 - (token - request * seq_q))) < (topk) ? (seq_lens_kv[request] - (seq_q - 1 - (token - request * seq_q))) : (topk));
            int valid = ((_min_1) > (0) ? (_min_1) : (0));
            int _min_2 = (((valid + 127) / 128 - tile0) < (steps) ? ((valid + 127) / 128 - tile0) : (steps));
            int count = ((_min_2) > (0) ? (_min_2) : (0));
            float row_max = -CUDART_INF_F;
            float row_sum = 0.0f;
            float lazy_gap = 4.0f / scale_log2;
            #pragma unroll 1
            for (int step = 0; step < count; step++) {
                int _stage_s_full = (int)((unsigned int)step % 2);
                int _parity_s_full = (int)((unsigned int)step / 2 % 2);
                mbarrier_wait(s_full_addr + (_stage_s_full) * 8, _parity_s_full);
                asm volatile("tcgen05.fence::after_thread_sync;");
                alignas(8) float scores[64];
                float tile_max = -CUDART_INF_F;
                #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
                #error "TmemLoadRed requires tcgen05.ld.red support (sm_103/sm_101-sm_110 family), not sm_100"
                #endif
                asm volatile(
                    "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, [%65];"
                    : "=f"(scores[0]), "=f"(scores[1]), "=f"(scores[2]), "=f"(scores[3]), "=f"(scores[4]), "=f"(scores[5]), "=f"(scores[6]), "=f"(scores[7]), "=f"(scores[8]), "=f"(scores[9]), "=f"(scores[10]), "=f"(scores[11]), "=f"(scores[12]), "=f"(scores[13]), "=f"(scores[14]), "=f"(scores[15]), "=f"(scores[16]), "=f"(scores[17]), "=f"(scores[18]), "=f"(scores[19]), "=f"(scores[20]), "=f"(scores[21]), "=f"(scores[22]), "=f"(scores[23]), "=f"(scores[24]), "=f"(scores[25]), "=f"(scores[26]), "=f"(scores[27]), "=f"(scores[28]), "=f"(scores[29]), "=f"(scores[30]), "=f"(scores[31]), "=f"(scores[32]), "=f"(scores[33]), "=f"(scores[34]), "=f"(scores[35]), "=f"(scores[36]), "=f"(scores[37]), "=f"(scores[38]), "=f"(scores[39]), "=f"(scores[40]), "=f"(scores[41]), "=f"(scores[42]), "=f"(scores[43]), "=f"(scores[44]), "=f"(scores[45]), "=f"(scores[46]), "=f"(scores[47]), "=f"(scores[48]), "=f"(scores[49]), "=f"(scores[50]), "=f"(scores[51]), "=f"(scores[52]), "=f"(scores[53]), "=f"(scores[54]), "=f"(scores[55]), "=f"(scores[56]), "=f"(scores[57]), "=f"(scores[58]), "=f"(scores[59]), "=f"(scores[60]), "=f"(scores[61]), "=f"(scores[62]), "=f"(scores[63]), "=f"(tile_max)
                    : "r"(taddr + (unsigned int)(step % 2 * 64 + tmem_lanes)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(s_empty_addr + ((int)((unsigned int)step % 2)) * 8), "r"(cta_rank - cta_rank % 2) : "memory");
                int rest = valid - ((tile0 + step) * 128 + token_half * 64);
                if (rest < 64) {
                    uint32_t _thresh_mask_3;
                    {
                        int _lim_4 = rest;
                        if (_lim_4 <= 0) { _thresh_mask_3 = 0u; }
                        else if (_lim_4 >= 32) { _thresh_mask_3 = 0xFFFFFFFFu; }
                        else {
                            asm volatile("{"
                                ".reg .u32 t;\n\t"
                                "shl.b32 t, 1, %1;\n\t"
                                "add.u32 %0, t, -1;\n\t"
                                "}" : "=r"(_thresh_mask_3) : "r"(_lim_4));
                        }
                    }
                    if (!(_thresh_mask_3 & (1u << 0))) scores[0] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 1))) scores[1] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 2))) scores[2] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 3))) scores[3] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 4))) scores[4] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 5))) scores[5] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 6))) scores[6] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 7))) scores[7] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 8))) scores[8] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 9))) scores[9] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 10))) scores[10] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 11))) scores[11] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 12))) scores[12] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 13))) scores[13] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 14))) scores[14] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 15))) scores[15] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 16))) scores[16] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 17))) scores[17] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 18))) scores[18] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 19))) scores[19] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 20))) scores[20] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 21))) scores[21] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 22))) scores[22] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 23))) scores[23] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 24))) scores[24] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 25))) scores[25] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 26))) scores[26] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 27))) scores[27] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 28))) scores[28] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 29))) scores[29] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 30))) scores[30] = -CUDART_INF_F;
                    if (!(_thresh_mask_3 & (1u << 31))) scores[31] = -CUDART_INF_F;
                    uint32_t _thresh_mask_5;
                    {
                        int _lim_6 = rest - 32;
                        if (_lim_6 <= 0) { _thresh_mask_5 = 0u; }
                        else if (_lim_6 >= 32) { _thresh_mask_5 = 0xFFFFFFFFu; }
                        else {
                            asm volatile("{"
                                ".reg .u32 t;\n\t"
                                "shl.b32 t, 1, %1;\n\t"
                                "add.u32 %0, t, -1;\n\t"
                                "}" : "=r"(_thresh_mask_5) : "r"(_lim_6));
                        }
                    }
                    if (!(_thresh_mask_5 & (1u << 0))) scores[32] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 1))) scores[33] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 2))) scores[34] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 3))) scores[35] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 4))) scores[36] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 5))) scores[37] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 6))) scores[38] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 7))) scores[39] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 8))) scores[40] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 9))) scores[41] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 10))) scores[42] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 11))) scores[43] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 12))) scores[44] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 13))) scores[45] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 14))) scores[46] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 15))) scores[47] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 16))) scores[48] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 17))) scores[49] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 18))) scores[50] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 19))) scores[51] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 20))) scores[52] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 21))) scores[53] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 22))) scores[54] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 23))) scores[55] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 24))) scores[56] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 25))) scores[57] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 26))) scores[58] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 27))) scores[59] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 28))) scores[60] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 29))) scores[61] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 30))) scores[62] = -CUDART_INF_F;
                    if (!(_thresh_mask_5 & (1u << 31))) scores[63] = -CUDART_INF_F;
                    tile_max = -CUDART_INF_F;
                    #pragma unroll
                    for (int i = 0; i < 64; i++) {
                        tile_max = max_noftz(tile_max, scores[i]);
                    }
                }
                smem_red[step % 2 * 128 + lane_row] = tile_max;
                asm volatile("barrier.sync 1, 128;" ::: "memory");
                tile_max = max_noftz(tile_max, smem_red[step % 2 * 128 + (lane_row ^ 64)]);
                float new_max;
                asm("max.f32 %0, %1, %2;" : "=f"(new_max) : "f"(row_max), "f"(tile_max));
                float factor = 1.0f;
                if (new_max > row_max + lazy_gap) {
                    if (row_max > -CUDART_INF_F) {
                        float _exp2_7 = approx_exp2((row_max - new_max) * scale_log2);
                        factor = _exp2_7;
                    }
                    row_max = new_max;
                }
                float base = 0.0f;
                if (row_max > -CUDART_INF_F) {
                    base = row_max * scale_log2 - 4.807355f;
                }
                const float2 _fma_b2_8 = {scale_log2, scale_log2};
                const float2 _fma_c2_9 = {-base, -base};
                #pragma unroll
                for (int _lf = 0; _lf < 32; _lf++)
                    fma_f32x2_inplace(&reinterpret_cast<float2*>(scores)[_lf], _fma_b2_8, _fma_c2_9);
                #pragma unroll
                for (int _le = 0; _le < 64; _le++) {
                    scores[_le] = approx_exp2(scores[_le]);
                }
                float tile_sum = 0.0f;
                #pragma unroll
                for (int i_1 = 0; i_1 < 64; i_1++) {
                    tile_sum = tile_sum + scores[i_1];
                }
                row_sum = row_sum * factor + tile_sum;
                int _stage_p_empty = (int)((unsigned int)step % 2);
                int _parity_p_empty = (int)((unsigned int)step / 2 % 2) ^ 1;
                mbarrier_wait(p_empty_addr + (_stage_p_empty) * 8, _parity_p_empty);
                smem_scale[step % 2 * 128 + lane_row] = factor;
                mbarrier_arrive(scale_full_addr + ((int)((unsigned int)step % 2)) * 8);
                alignas(8) unsigned int p_words[16];
                {
                    uint32_t _packed;
                    asm volatile("{\n\t"
                        ".reg .b16 _lo;\n\t"
                        ".reg .b16 _hi;\n\t"
                        "cvt.rn.satfinite.e4m3x2.f32 _lo, %2, %1;\n\t"
                        "cvt.rn.satfinite.e4m3x2.f32 _hi, %4, %3;\n\t"
                        "mov.b32 %0, {_lo, _hi};\n\t"
                        "}"
                        : "=r"(_packed) : "f"(scores[0]), "f"(scores[1]),
                                           "f"(scores[2]), "f"(scores[3]));
                    p_words[0] = _packed;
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
                        : "=r"(_packed) : "f"(scores[4]), "f"(scores[5]),
                                           "f"(scores[6]), "f"(scores[7]));
                    p_words[1] = _packed;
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
                        : "=r"(_packed) : "f"(scores[8]), "f"(scores[9]),
                                           "f"(scores[10]), "f"(scores[11]));
                    p_words[2] = _packed;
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
                        : "=r"(_packed) : "f"(scores[12]), "f"(scores[13]),
                                           "f"(scores[14]), "f"(scores[15]));
                    p_words[3] = _packed;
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
                        : "=r"(_packed) : "f"(scores[16]), "f"(scores[17]),
                                           "f"(scores[18]), "f"(scores[19]));
                    p_words[4] = _packed;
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
                        : "=r"(_packed) : "f"(scores[20]), "f"(scores[21]),
                                           "f"(scores[22]), "f"(scores[23]));
                    p_words[5] = _packed;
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
                        : "=r"(_packed) : "f"(scores[24]), "f"(scores[25]),
                                           "f"(scores[26]), "f"(scores[27]));
                    p_words[6] = _packed;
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
                        : "=r"(_packed) : "f"(scores[28]), "f"(scores[29]),
                                           "f"(scores[30]), "f"(scores[31]));
                    p_words[7] = _packed;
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
                        : "=r"(_packed) : "f"(scores[32]), "f"(scores[33]),
                                           "f"(scores[34]), "f"(scores[35]));
                    p_words[8] = _packed;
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
                        : "=r"(_packed) : "f"(scores[36]), "f"(scores[37]),
                                           "f"(scores[38]), "f"(scores[39]));
                    p_words[9] = _packed;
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
                        : "=r"(_packed) : "f"(scores[40]), "f"(scores[41]),
                                           "f"(scores[42]), "f"(scores[43]));
                    p_words[10] = _packed;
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
                        : "=r"(_packed) : "f"(scores[44]), "f"(scores[45]),
                                           "f"(scores[46]), "f"(scores[47]));
                    p_words[11] = _packed;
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
                        : "=r"(_packed) : "f"(scores[48]), "f"(scores[49]),
                                           "f"(scores[50]), "f"(scores[51]));
                    p_words[12] = _packed;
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
                        : "=r"(_packed) : "f"(scores[52]), "f"(scores[53]),
                                           "f"(scores[54]), "f"(scores[55]));
                    p_words[13] = _packed;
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
                        : "=r"(_packed) : "f"(scores[56]), "f"(scores[57]),
                                           "f"(scores[58]), "f"(scores[59]));
                    p_words[14] = _packed;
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
                        : "=r"(_packed) : "f"(scores[60]), "f"(scores[61]),
                                           "f"(scores[62]), "f"(scores[63]));
                    p_words[15] = _packed;
                }
                unsigned int p_row = smem_p_addr + (unsigned int)(step % 2 * 8192 + head_row * 128);
                const int piece_0 = token_half * 4;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(p_row + (unsigned int)(piece_0 / 8 * 8192 + (piece_0 % 8 ^ head_row & 7) * 16)), "r"(p_words[0]), "r"(p_words[1]), "r"(p_words[2]), "r"(p_words[3]) : "memory");
                const int piece_1 = token_half * 4 + 1;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(p_row + (unsigned int)(piece_1 / 8 * 8192 + (piece_1 % 8 ^ head_row & 7) * 16)), "r"(p_words[4]), "r"(p_words[5]), "r"(p_words[6]), "r"(p_words[7]) : "memory");
                const int piece_2 = token_half * 4 + 2;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(p_row + (unsigned int)(piece_2 / 8 * 8192 + (piece_2 % 8 ^ head_row & 7) * 16)), "r"(p_words[8]), "r"(p_words[9]), "r"(p_words[10]), "r"(p_words[11]) : "memory");
                const int piece_3 = token_half * 4 + 3;
                asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(p_row + (unsigned int)(piece_3 / 8 * 8192 + (piece_3 % 8 ^ head_row & 7) * 16)), "r"(p_words[12]), "r"(p_words[13]), "r"(p_words[14]), "r"(p_words[15]) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(p_full_addr + ((int)((unsigned int)step % 2)) * 8), "r"(cta_rank - cta_rank % 2) : "memory");
            }
            if (warp == 0) {
                if (elect_sync()) {
                    asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(ring_free_addr), "r"(0 + cta_rank % 2) : "memory");
                    asm volatile(
                        "{\n\t"
                        ".reg .b32 remAddr32;\n\t"
                        "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [remAddr32];\n\t"
                        "}"
                        :: "r"(ring_free_addr), "r"(2 + cta_rank % 2) : "memory");
                }
            }
            smem_sum[lane_row] = row_sum;
            smem_max[lane_row] = row_max;
            asm volatile("barrier.sync 1, 128;" ::: "memory");
            mbarrier_arrive(sum_full_addr);
            asm volatile("barrier.sync 2, 256;" ::: "memory");
            asm volatile("tcgen05.fence::after_thread_sync;");
            if (count > 0) {
                float total = row_sum + smem_sum[lane_row ^ 64];
                float inv = 0.0f;
                if (total > 0.0f) {
                    float _rcp_10 = approx_rcp(total);
                    inv = _rcp_10;
                }
                int head = cta_rank % 2 * 64 + head_row;
                mbarrier_wait_cluster_hint(ring_free_addr, 0, 10000000);
                int owner = head_row / 32 * 2 + cta_rank % 2;
                alignas(8) float o_cols_0[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_0[0]), "=f"(o_cols_0[1]), "=f"(o_cols_0[2]), "=f"(o_cols_0[3]), "=f"(o_cols_0[4]), "=f"(o_cols_0[5]), "=f"(o_cols_0[6]), "=f"(o_cols_0[7]), "=f"(o_cols_0[8]), "=f"(o_cols_0[9]), "=f"(o_cols_0[10]), "=f"(o_cols_0[11]), "=f"(o_cols_0[12]), "=f"(o_cols_0[13]), "=f"(o_cols_0[14]), "=f"(o_cols_0[15]), "=f"(o_cols_0[16]), "=f"(o_cols_0[17]), "=f"(o_cols_0[18]), "=f"(o_cols_0[19]), "=f"(o_cols_0[20]), "=f"(o_cols_0[21]), "=f"(o_cols_0[22]), "=f"(o_cols_0[23]), "=f"(o_cols_0[24]), "=f"(o_cols_0[25]), "=f"(o_cols_0[26]), "=f"(o_cols_0[27]), "=f"(o_cols_0[28]), "=f"(o_cols_0[29]), "=f"(o_cols_0[30]), "=f"(o_cols_0[31])
                    : "r"(taddr + (unsigned int)(384 + tmem_lanes)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_11 = {inv, inv};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_0)[_ls], _scale2_11);
                alignas(8) unsigned int packed_0[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_0[_lp*2 + 0], o_cols_0[_lp*2+1 + 0]));
                    packed_0[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_0;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_0) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_12;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_12) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_0), "r"(packed_0[0]), "r"(packed_0[1]), "r"(packed_0[2]), "r"(packed_0[3]), "r"(_mbar_peer_12) : "memory");
                uint32_t dst_piece_1;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_1) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 1) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_13;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_13) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_1), "r"(packed_0[4]), "r"(packed_0[5]), "r"(packed_0[6]), "r"(packed_0[7]), "r"(_mbar_peer_13) : "memory");
                uint32_t dst_piece_2;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_2) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 2) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_14;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_14) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_2), "r"(packed_0[8]), "r"(packed_0[9]), "r"(packed_0[10]), "r"(packed_0[11]), "r"(_mbar_peer_14) : "memory");
                uint32_t dst_piece_3;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_3) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 3) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_15;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_15) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_3), "r"(packed_0[12]), "r"(packed_0[13]), "r"(packed_0[14]), "r"(packed_0[15]), "r"(_mbar_peer_15) : "memory");
                alignas(8) float o_cols_1[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_1[0]), "=f"(o_cols_1[1]), "=f"(o_cols_1[2]), "=f"(o_cols_1[3]), "=f"(o_cols_1[4]), "=f"(o_cols_1[5]), "=f"(o_cols_1[6]), "=f"(o_cols_1[7]), "=f"(o_cols_1[8]), "=f"(o_cols_1[9]), "=f"(o_cols_1[10]), "=f"(o_cols_1[11]), "=f"(o_cols_1[12]), "=f"(o_cols_1[13]), "=f"(o_cols_1[14]), "=f"(o_cols_1[15]), "=f"(o_cols_1[16]), "=f"(o_cols_1[17]), "=f"(o_cols_1[18]), "=f"(o_cols_1[19]), "=f"(o_cols_1[20]), "=f"(o_cols_1[21]), "=f"(o_cols_1[22]), "=f"(o_cols_1[23]), "=f"(o_cols_1[24]), "=f"(o_cols_1[25]), "=f"(o_cols_1[26]), "=f"(o_cols_1[27]), "=f"(o_cols_1[28]), "=f"(o_cols_1[29]), "=f"(o_cols_1[30]), "=f"(o_cols_1[31])
                    : "r"(taddr + (unsigned int)(416 + tmem_lanes)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_16 = {inv, inv};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_1)[_ls], _scale2_16);
                alignas(8) unsigned int packed_1[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_1[_lp*2 + 0], o_cols_1[_lp*2+1 + 0]));
                    packed_1[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_4;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_4) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 4) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_17;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_17) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_4), "r"(packed_1[0]), "r"(packed_1[1]), "r"(packed_1[2]), "r"(packed_1[3]), "r"(_mbar_peer_17) : "memory");
                uint32_t dst_piece_5;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_5) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 4 + 1) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_18;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_18) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_5), "r"(packed_1[4]), "r"(packed_1[5]), "r"(packed_1[6]), "r"(packed_1[7]), "r"(_mbar_peer_18) : "memory");
                uint32_t dst_piece_6;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_6) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 4 + 2) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_19;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_19) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_6), "r"(packed_1[8]), "r"(packed_1[9]), "r"(packed_1[10]), "r"(packed_1[11]), "r"(_mbar_peer_19) : "memory");
                uint32_t dst_piece_7;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_7) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 4 + 3) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_20;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_20) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_7), "r"(packed_1[12]), "r"(packed_1[13]), "r"(packed_1[14]), "r"(packed_1[15]), "r"(_mbar_peer_20) : "memory");
                alignas(8) float o_cols_2[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_2[0]), "=f"(o_cols_2[1]), "=f"(o_cols_2[2]), "=f"(o_cols_2[3]), "=f"(o_cols_2[4]), "=f"(o_cols_2[5]), "=f"(o_cols_2[6]), "=f"(o_cols_2[7]), "=f"(o_cols_2[8]), "=f"(o_cols_2[9]), "=f"(o_cols_2[10]), "=f"(o_cols_2[11]), "=f"(o_cols_2[12]), "=f"(o_cols_2[13]), "=f"(o_cols_2[14]), "=f"(o_cols_2[15]), "=f"(o_cols_2[16]), "=f"(o_cols_2[17]), "=f"(o_cols_2[18]), "=f"(o_cols_2[19]), "=f"(o_cols_2[20]), "=f"(o_cols_2[21]), "=f"(o_cols_2[22]), "=f"(o_cols_2[23]), "=f"(o_cols_2[24]), "=f"(o_cols_2[25]), "=f"(o_cols_2[26]), "=f"(o_cols_2[27]), "=f"(o_cols_2[28]), "=f"(o_cols_2[29]), "=f"(o_cols_2[30]), "=f"(o_cols_2[31])
                    : "r"(taddr + (unsigned int)(448 + tmem_lanes)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_21 = {inv, inv};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_2)[_ls], _scale2_21);
                alignas(8) unsigned int packed_2[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_2[_lp*2 + 0], o_cols_2[_lp*2+1 + 0]));
                    packed_2[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_8;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_8) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 8) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_22;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_22) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_8), "r"(packed_2[0]), "r"(packed_2[1]), "r"(packed_2[2]), "r"(packed_2[3]), "r"(_mbar_peer_22) : "memory");
                uint32_t dst_piece_9;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_9) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 8 + 1) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_23;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_23) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_9), "r"(packed_2[4]), "r"(packed_2[5]), "r"(packed_2[6]), "r"(packed_2[7]), "r"(_mbar_peer_23) : "memory");
                uint32_t dst_piece_10;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_10) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 8 + 2) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_24;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_24) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_10), "r"(packed_2[8]), "r"(packed_2[9]), "r"(packed_2[10]), "r"(packed_2[11]), "r"(_mbar_peer_24) : "memory");
                uint32_t dst_piece_11;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_11) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 8 + 3) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_25;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_25) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_11), "r"(packed_2[12]), "r"(packed_2[13]), "r"(packed_2[14]), "r"(packed_2[15]), "r"(_mbar_peer_25) : "memory");
                alignas(8) float o_cols_3[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_3[0]), "=f"(o_cols_3[1]), "=f"(o_cols_3[2]), "=f"(o_cols_3[3]), "=f"(o_cols_3[4]), "=f"(o_cols_3[5]), "=f"(o_cols_3[6]), "=f"(o_cols_3[7]), "=f"(o_cols_3[8]), "=f"(o_cols_3[9]), "=f"(o_cols_3[10]), "=f"(o_cols_3[11]), "=f"(o_cols_3[12]), "=f"(o_cols_3[13]), "=f"(o_cols_3[14]), "=f"(o_cols_3[15]), "=f"(o_cols_3[16]), "=f"(o_cols_3[17]), "=f"(o_cols_3[18]), "=f"(o_cols_3[19]), "=f"(o_cols_3[20]), "=f"(o_cols_3[21]), "=f"(o_cols_3[22]), "=f"(o_cols_3[23]), "=f"(o_cols_3[24]), "=f"(o_cols_3[25]), "=f"(o_cols_3[26]), "=f"(o_cols_3[27]), "=f"(o_cols_3[28]), "=f"(o_cols_3[29]), "=f"(o_cols_3[30]), "=f"(o_cols_3[31])
                    : "r"(taddr + (unsigned int)(480 + tmem_lanes)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_26 = {inv, inv};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_3)[_ls], _scale2_26);
                alignas(8) unsigned int packed_3[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_3[_lp*2 + 0], o_cols_3[_lp*2+1 + 0]));
                    packed_3[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_12;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_12) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 12) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_27;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_27) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_12), "r"(packed_3[0]), "r"(packed_3[1]), "r"(packed_3[2]), "r"(packed_3[3]), "r"(_mbar_peer_27) : "memory");
                uint32_t dst_piece_13;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_13) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 12 + 1) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_28;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_28) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_13), "r"(packed_3[4]), "r"(packed_3[5]), "r"(packed_3[6]), "r"(packed_3[7]), "r"(_mbar_peer_28) : "memory");
                uint32_t dst_piece_14;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_14) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 12 + 2) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_29;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_29) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_14), "r"(packed_3[8]), "r"(packed_3[9]), "r"(packed_3[10]), "r"(packed_3[11]), "r"(_mbar_peer_29) : "memory");
                uint32_t dst_piece_15;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_15) : "r"(recv_o_addr + (unsigned int)(((split * 64 + 32 + 16 * token_half + 12 + 3) * 32 + head_row % 32) * 16)), "r"(owner));
                uint32_t _mbar_peer_30;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_30) : "r"(red_full_addr), "r"(owner));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_15), "r"(packed_3[12]), "r"(packed_3[13]), "r"(packed_3[14]), "r"(packed_3[15]), "r"(_mbar_peer_30) : "memory");
            } else if (split < 0) {
                alignas(8) unsigned int zeros[8];
                zeros[0] = 0;
                zeros[1] = 0;
                zeros[2] = 0;
                zeros[3] = 0;
                zeros[4] = 0;
                zeros[5] = 0;
                zeros[6] = 0;
                zeros[7] = 0;
                {
                    const unsigned* _raw_stv8_31 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 0)), "r"(_raw_stv8_31[0]), "r"(_raw_stv8_31[1]), "r"(_raw_stv8_31[2]), "r"(_raw_stv8_31[3]), "r"(_raw_stv8_31[4]), "r"(_raw_stv8_31[5]), "r"(_raw_stv8_31[6]), "r"(_raw_stv8_31[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_32 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 16)), "r"(_raw_stv8_32[0]), "r"(_raw_stv8_32[1]), "r"(_raw_stv8_32[2]), "r"(_raw_stv8_32[3]), "r"(_raw_stv8_32[4]), "r"(_raw_stv8_32[5]), "r"(_raw_stv8_32[6]), "r"(_raw_stv8_32[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_33 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 32)), "r"(_raw_stv8_33[0]), "r"(_raw_stv8_33[1]), "r"(_raw_stv8_33[2]), "r"(_raw_stv8_33[3]), "r"(_raw_stv8_33[4]), "r"(_raw_stv8_33[5]), "r"(_raw_stv8_33[6]), "r"(_raw_stv8_33[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_34 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 48)), "r"(_raw_stv8_34[0]), "r"(_raw_stv8_34[1]), "r"(_raw_stv8_34[2]), "r"(_raw_stv8_34[3]), "r"(_raw_stv8_34[4]), "r"(_raw_stv8_34[5]), "r"(_raw_stv8_34[6]), "r"(_raw_stv8_34[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_35 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 64)), "r"(_raw_stv8_35[0]), "r"(_raw_stv8_35[1]), "r"(_raw_stv8_35[2]), "r"(_raw_stv8_35[3]), "r"(_raw_stv8_35[4]), "r"(_raw_stv8_35[5]), "r"(_raw_stv8_35[6]), "r"(_raw_stv8_35[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_36 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 80)), "r"(_raw_stv8_36[0]), "r"(_raw_stv8_36[1]), "r"(_raw_stv8_36[2]), "r"(_raw_stv8_36[3]), "r"(_raw_stv8_36[4]), "r"(_raw_stv8_36[5]), "r"(_raw_stv8_36[6]), "r"(_raw_stv8_36[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_37 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 96)), "r"(_raw_stv8_37[0]), "r"(_raw_stv8_37[1]), "r"(_raw_stv8_37[2]), "r"(_raw_stv8_37[3]), "r"(_raw_stv8_37[4]), "r"(_raw_stv8_37[5]), "r"(_raw_stv8_37[6]), "r"(_raw_stv8_37[7]) : "memory");
                }
                {
                    const unsigned* _raw_stv8_38 = reinterpret_cast<const unsigned*>(zeros);
                    asm volatile(
                        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                        :: "l"((void*)(O + ((token * 128 + cta_rank % 2 * 64 + head_row) * 512 + 256 + token_half * 128) + 112)), "r"(_raw_stv8_38[0]), "r"(_raw_stv8_38[1]), "r"(_raw_stv8_38[2]), "r"(_raw_stv8_38[3]), "r"(_raw_stv8_38[4]), "r"(_raw_stv8_38[5]), "r"(_raw_stv8_38[6]), "r"(_raw_stv8_38[7]) : "memory");
                }
            }
            int own = cta_rank / 2;
            int heads = ((32) < (64 - own * 32) ? (32) : (64 - own * 32));
            int tiles = (valid + 127) / 128;
            int live = (((tiles + steps - 1) / steps) < (2) ? ((tiles + steps - 1) / steps) : (2));
            if (warp == 4) {
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(red_full_addr, heads * (8 + live * 1024));
                }
            }
            mbarrier_wait_cluster_hint(red_full_addr, 0, 10000000);
            int d0 = (128 + lane_row) % 32 * 16;
            int lh_0 = (128 + lane_row) / 32;
            lh_0 = (128 + lane_row) % 32;
            d0 = (128 + lane_row) / 32 * 16;
            if (lh_0 < heads) {
                alignas(8) float lse_0[2];
                lse_0[0] = recv_l[lh_0];
                lse_0[1] = recv_l[32 + lh_0];
                float m_0 = -CUDART_INF_F;
                m_0 = max_noftz(m_0, lse_0[0]);
                m_0 = max_noftz(m_0, lse_0[1]);
                alignas(8) float acc_0[16];
                acc_0[0] = 0.0f;
                acc_0[1] = 0.0f;
                acc_0[2] = 0.0f;
                acc_0[3] = 0.0f;
                acc_0[4] = 0.0f;
                acc_0[5] = 0.0f;
                acc_0[6] = 0.0f;
                acc_0[7] = 0.0f;
                acc_0[8] = 0.0f;
                acc_0[9] = 0.0f;
                acc_0[10] = 0.0f;
                acc_0[11] = 0.0f;
                acc_0[12] = 0.0f;
                acc_0[13] = 0.0f;
                acc_0[14] = 0.0f;
                acc_0[15] = 0.0f;
                if (m_0 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_0[16];
                    words_0[0] = 0;
                    words_0[1] = 0;
                    words_0[2] = 0;
                    words_0[3] = 0;
                    words_0[4] = 0;
                    words_0[5] = 0;
                    words_0[6] = 0;
                    words_0[7] = 0;
                    if (lse_0[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0 / 8 * 32 + lh_0) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_0[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0 / 8 + 1) * 32 + lh_0) * 16)));
                    }
                    words_0[8] = 0;
                    words_0[9] = 0;
                    words_0[10] = 0;
                    words_0[11] = 0;
                    words_0[12] = 0;
                    words_0[13] = 0;
                    words_0[14] = 0;
                    words_0[15] = 0;
                    if (lse_0[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_0[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8) * 32 + lh_0) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_0[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_0[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8 + 1) * 32 + lh_0) * 16)));
                    }
                    float den_0 = 0.0f;
                    float _sub_41;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_41) : "f"(lse_0[0]), "f"(m_0));
                    float _exp2_40 = approx_exp2_noftz(_sub_41);
                    float _add_39;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_39) : "f"(den_0), "f"(_exp2_40));
                    den_0 = _add_39;
                    float _sub_44;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_44) : "f"(lse_0[1]), "f"(m_0));
                    float _exp2_43 = approx_exp2_noftz(_sub_44);
                    float _add_42;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_42) : "f"(den_0), "f"(_exp2_43));
                    den_0 = _add_42;
                    alignas(8) float w_0[2];
                    float _sub_47;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_47) : "f"(lse_0[0]), "f"(m_0));
                    float _exp2_46 = approx_exp2_noftz(_sub_47);
                    float _fdiv_45 = __fdiv_rn(_exp2_46, den_0);
                    w_0[0] = _fdiv_45;
                    float _sub_50;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_50) : "f"(lse_0[1]), "f"(m_0));
                    float _exp2_49 = approx_exp2_noftz(_sub_50);
                    float _fdiv_48 = __fdiv_rn(_exp2_49, den_0);
                    w_0[1] = _fdiv_48;
                    acc_0[0] = __fmaf_rn(w_0[0], __uint_as_float(words_0[0] << 16), acc_0[0]);
                    acc_0[1] = __fmaf_rn(w_0[0], __uint_as_float(words_0[0] & 4294901760u), acc_0[1]);
                    acc_0[2] = __fmaf_rn(w_0[0], __uint_as_float(words_0[1] << 16), acc_0[2]);
                    acc_0[3] = __fmaf_rn(w_0[0], __uint_as_float(words_0[1] & 4294901760u), acc_0[3]);
                    acc_0[4] = __fmaf_rn(w_0[0], __uint_as_float(words_0[2] << 16), acc_0[4]);
                    acc_0[5] = __fmaf_rn(w_0[0], __uint_as_float(words_0[2] & 4294901760u), acc_0[5]);
                    acc_0[6] = __fmaf_rn(w_0[0], __uint_as_float(words_0[3] << 16), acc_0[6]);
                    acc_0[7] = __fmaf_rn(w_0[0], __uint_as_float(words_0[3] & 4294901760u), acc_0[7]);
                    acc_0[8] = __fmaf_rn(w_0[0], __uint_as_float(words_0[4] << 16), acc_0[8]);
                    acc_0[9] = __fmaf_rn(w_0[0], __uint_as_float(words_0[4] & 4294901760u), acc_0[9]);
                    acc_0[10] = __fmaf_rn(w_0[0], __uint_as_float(words_0[5] << 16), acc_0[10]);
                    acc_0[11] = __fmaf_rn(w_0[0], __uint_as_float(words_0[5] & 4294901760u), acc_0[11]);
                    acc_0[12] = __fmaf_rn(w_0[0], __uint_as_float(words_0[6] << 16), acc_0[12]);
                    acc_0[13] = __fmaf_rn(w_0[0], __uint_as_float(words_0[6] & 4294901760u), acc_0[13]);
                    acc_0[14] = __fmaf_rn(w_0[0], __uint_as_float(words_0[7] << 16), acc_0[14]);
                    acc_0[15] = __fmaf_rn(w_0[0], __uint_as_float(words_0[7] & 4294901760u), acc_0[15]);
                    acc_0[0] = __fmaf_rn(w_0[1], __uint_as_float(words_0[8] << 16), acc_0[0]);
                    acc_0[1] = __fmaf_rn(w_0[1], __uint_as_float(words_0[8] & 4294901760u), acc_0[1]);
                    acc_0[2] = __fmaf_rn(w_0[1], __uint_as_float(words_0[9] << 16), acc_0[2]);
                    acc_0[3] = __fmaf_rn(w_0[1], __uint_as_float(words_0[9] & 4294901760u), acc_0[3]);
                    acc_0[4] = __fmaf_rn(w_0[1], __uint_as_float(words_0[10] << 16), acc_0[4]);
                    acc_0[5] = __fmaf_rn(w_0[1], __uint_as_float(words_0[10] & 4294901760u), acc_0[5]);
                    acc_0[6] = __fmaf_rn(w_0[1], __uint_as_float(words_0[11] << 16), acc_0[6]);
                    acc_0[7] = __fmaf_rn(w_0[1], __uint_as_float(words_0[11] & 4294901760u), acc_0[7]);
                    acc_0[8] = __fmaf_rn(w_0[1], __uint_as_float(words_0[12] << 16), acc_0[8]);
                    acc_0[9] = __fmaf_rn(w_0[1], __uint_as_float(words_0[12] & 4294901760u), acc_0[9]);
                    acc_0[10] = __fmaf_rn(w_0[1], __uint_as_float(words_0[13] << 16), acc_0[10]);
                    acc_0[11] = __fmaf_rn(w_0[1], __uint_as_float(words_0[13] & 4294901760u), acc_0[11]);
                    acc_0[12] = __fmaf_rn(w_0[1], __uint_as_float(words_0[14] << 16), acc_0[12]);
                    acc_0[13] = __fmaf_rn(w_0[1], __uint_as_float(words_0[14] & 4294901760u), acc_0[13]);
                    acc_0[14] = __fmaf_rn(w_0[1], __uint_as_float(words_0[15] << 16), acc_0[14]);
                    acc_0[15] = __fmaf_rn(w_0[1], __uint_as_float(words_0[15] & 4294901760u), acc_0[15]);
                }
                alignas(8) unsigned int packed_o_0[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_0[_lp*2 + 0], acc_0[_lp*2+1 + 0]));
                    packed_o_0[_lp] = *(uint32_t*)&_bf2;
                }
                int head_0 = cta_rank % 2 * 64 + own * 32 + lh_0;
                reinterpret_cast<int4*>(O + ((token * 128 + head_0) * 512 + d0))[0] = reinterpret_cast<int4*>(packed_o_0)[0];
                reinterpret_cast<int4*>(O + ((token * 128 + head_0) * 512 + d0 + 8))[0] = reinterpret_cast<int4*>(packed_o_0 + (4))[0];
            }
            int lh_1 = 8 + (128 + lane_row) / 32;
            lh_1 = (256 + (128 + lane_row)) % 32;
            d0 = (256 + (128 + lane_row)) / 32 * 16;
            if (lh_1 < heads) {
                alignas(8) float lse_1[2];
                lse_1[0] = recv_l[lh_1];
                lse_1[1] = recv_l[32 + lh_1];
                float m_1 = -CUDART_INF_F;
                m_1 = max_noftz(m_1, lse_1[0]);
                m_1 = max_noftz(m_1, lse_1[1]);
                alignas(8) float acc_1[16];
                acc_1[0] = 0.0f;
                acc_1[1] = 0.0f;
                acc_1[2] = 0.0f;
                acc_1[3] = 0.0f;
                acc_1[4] = 0.0f;
                acc_1[5] = 0.0f;
                acc_1[6] = 0.0f;
                acc_1[7] = 0.0f;
                acc_1[8] = 0.0f;
                acc_1[9] = 0.0f;
                acc_1[10] = 0.0f;
                acc_1[11] = 0.0f;
                acc_1[12] = 0.0f;
                acc_1[13] = 0.0f;
                acc_1[14] = 0.0f;
                acc_1[15] = 0.0f;
                if (m_1 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_1[16];
                    words_1[0] = 0;
                    words_1[1] = 0;
                    words_1[2] = 0;
                    words_1[3] = 0;
                    words_1[4] = 0;
                    words_1[5] = 0;
                    words_1[6] = 0;
                    words_1[7] = 0;
                    if (lse_1[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0 / 8 * 32 + lh_1) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_1[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0 / 8 + 1) * 32 + lh_1) * 16)));
                    }
                    words_1[8] = 0;
                    words_1[9] = 0;
                    words_1[10] = 0;
                    words_1[11] = 0;
                    words_1[12] = 0;
                    words_1[13] = 0;
                    words_1[14] = 0;
                    words_1[15] = 0;
                    if (lse_1[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_1[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8) * 32 + lh_1) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_1[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_1[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8 + 1) * 32 + lh_1) * 16)));
                    }
                    float den_1 = 0.0f;
                    float _sub_53;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_53) : "f"(lse_1[0]), "f"(m_1));
                    float _exp2_52 = approx_exp2_noftz(_sub_53);
                    float _add_51;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_51) : "f"(den_1), "f"(_exp2_52));
                    den_1 = _add_51;
                    float _sub_56;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_56) : "f"(lse_1[1]), "f"(m_1));
                    float _exp2_55 = approx_exp2_noftz(_sub_56);
                    float _add_54;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_54) : "f"(den_1), "f"(_exp2_55));
                    den_1 = _add_54;
                    alignas(8) float w_1[2];
                    float _sub_59;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_59) : "f"(lse_1[0]), "f"(m_1));
                    float _exp2_58 = approx_exp2_noftz(_sub_59);
                    float _fdiv_57 = __fdiv_rn(_exp2_58, den_1);
                    w_1[0] = _fdiv_57;
                    float _sub_62;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_62) : "f"(lse_1[1]), "f"(m_1));
                    float _exp2_61 = approx_exp2_noftz(_sub_62);
                    float _fdiv_60 = __fdiv_rn(_exp2_61, den_1);
                    w_1[1] = _fdiv_60;
                    acc_1[0] = __fmaf_rn(w_1[0], __uint_as_float(words_1[0] << 16), acc_1[0]);
                    acc_1[1] = __fmaf_rn(w_1[0], __uint_as_float(words_1[0] & 4294901760u), acc_1[1]);
                    acc_1[2] = __fmaf_rn(w_1[0], __uint_as_float(words_1[1] << 16), acc_1[2]);
                    acc_1[3] = __fmaf_rn(w_1[0], __uint_as_float(words_1[1] & 4294901760u), acc_1[3]);
                    acc_1[4] = __fmaf_rn(w_1[0], __uint_as_float(words_1[2] << 16), acc_1[4]);
                    acc_1[5] = __fmaf_rn(w_1[0], __uint_as_float(words_1[2] & 4294901760u), acc_1[5]);
                    acc_1[6] = __fmaf_rn(w_1[0], __uint_as_float(words_1[3] << 16), acc_1[6]);
                    acc_1[7] = __fmaf_rn(w_1[0], __uint_as_float(words_1[3] & 4294901760u), acc_1[7]);
                    acc_1[8] = __fmaf_rn(w_1[0], __uint_as_float(words_1[4] << 16), acc_1[8]);
                    acc_1[9] = __fmaf_rn(w_1[0], __uint_as_float(words_1[4] & 4294901760u), acc_1[9]);
                    acc_1[10] = __fmaf_rn(w_1[0], __uint_as_float(words_1[5] << 16), acc_1[10]);
                    acc_1[11] = __fmaf_rn(w_1[0], __uint_as_float(words_1[5] & 4294901760u), acc_1[11]);
                    acc_1[12] = __fmaf_rn(w_1[0], __uint_as_float(words_1[6] << 16), acc_1[12]);
                    acc_1[13] = __fmaf_rn(w_1[0], __uint_as_float(words_1[6] & 4294901760u), acc_1[13]);
                    acc_1[14] = __fmaf_rn(w_1[0], __uint_as_float(words_1[7] << 16), acc_1[14]);
                    acc_1[15] = __fmaf_rn(w_1[0], __uint_as_float(words_1[7] & 4294901760u), acc_1[15]);
                    acc_1[0] = __fmaf_rn(w_1[1], __uint_as_float(words_1[8] << 16), acc_1[0]);
                    acc_1[1] = __fmaf_rn(w_1[1], __uint_as_float(words_1[8] & 4294901760u), acc_1[1]);
                    acc_1[2] = __fmaf_rn(w_1[1], __uint_as_float(words_1[9] << 16), acc_1[2]);
                    acc_1[3] = __fmaf_rn(w_1[1], __uint_as_float(words_1[9] & 4294901760u), acc_1[3]);
                    acc_1[4] = __fmaf_rn(w_1[1], __uint_as_float(words_1[10] << 16), acc_1[4]);
                    acc_1[5] = __fmaf_rn(w_1[1], __uint_as_float(words_1[10] & 4294901760u), acc_1[5]);
                    acc_1[6] = __fmaf_rn(w_1[1], __uint_as_float(words_1[11] << 16), acc_1[6]);
                    acc_1[7] = __fmaf_rn(w_1[1], __uint_as_float(words_1[11] & 4294901760u), acc_1[7]);
                    acc_1[8] = __fmaf_rn(w_1[1], __uint_as_float(words_1[12] << 16), acc_1[8]);
                    acc_1[9] = __fmaf_rn(w_1[1], __uint_as_float(words_1[12] & 4294901760u), acc_1[9]);
                    acc_1[10] = __fmaf_rn(w_1[1], __uint_as_float(words_1[13] << 16), acc_1[10]);
                    acc_1[11] = __fmaf_rn(w_1[1], __uint_as_float(words_1[13] & 4294901760u), acc_1[11]);
                    acc_1[12] = __fmaf_rn(w_1[1], __uint_as_float(words_1[14] << 16), acc_1[12]);
                    acc_1[13] = __fmaf_rn(w_1[1], __uint_as_float(words_1[14] & 4294901760u), acc_1[13]);
                    acc_1[14] = __fmaf_rn(w_1[1], __uint_as_float(words_1[15] << 16), acc_1[14]);
                    acc_1[15] = __fmaf_rn(w_1[1], __uint_as_float(words_1[15] & 4294901760u), acc_1[15]);
                }
                alignas(8) unsigned int packed_o_1[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_1[_lp*2 + 0], acc_1[_lp*2+1 + 0]));
                    packed_o_1[_lp] = *(uint32_t*)&_bf2;
                }
                int head_1 = cta_rank % 2 * 64 + own * 32 + lh_1;
                reinterpret_cast<int4*>(O + ((token * 128 + head_1) * 512 + d0))[0] = reinterpret_cast<int4*>(packed_o_1)[0];
                reinterpret_cast<int4*>(O + ((token * 128 + head_1) * 512 + d0 + 8))[0] = reinterpret_cast<int4*>(packed_o_1 + (4))[0];
            }
            int lh_2 = 16 + (128 + lane_row) / 32;
            lh_2 = (512 + (128 + lane_row)) % 32;
            d0 = (512 + (128 + lane_row)) / 32 * 16;
            if (lh_2 < heads) {
                alignas(8) float lse_2[2];
                lse_2[0] = recv_l[lh_2];
                lse_2[1] = recv_l[32 + lh_2];
                float m_2 = -CUDART_INF_F;
                m_2 = max_noftz(m_2, lse_2[0]);
                m_2 = max_noftz(m_2, lse_2[1]);
                alignas(8) float acc_2[16];
                acc_2[0] = 0.0f;
                acc_2[1] = 0.0f;
                acc_2[2] = 0.0f;
                acc_2[3] = 0.0f;
                acc_2[4] = 0.0f;
                acc_2[5] = 0.0f;
                acc_2[6] = 0.0f;
                acc_2[7] = 0.0f;
                acc_2[8] = 0.0f;
                acc_2[9] = 0.0f;
                acc_2[10] = 0.0f;
                acc_2[11] = 0.0f;
                acc_2[12] = 0.0f;
                acc_2[13] = 0.0f;
                acc_2[14] = 0.0f;
                acc_2[15] = 0.0f;
                if (m_2 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_2[16];
                    words_2[0] = 0;
                    words_2[1] = 0;
                    words_2[2] = 0;
                    words_2[3] = 0;
                    words_2[4] = 0;
                    words_2[5] = 0;
                    words_2[6] = 0;
                    words_2[7] = 0;
                    if (lse_2[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0 / 8 * 32 + lh_2) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_2[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0 / 8 + 1) * 32 + lh_2) * 16)));
                    }
                    words_2[8] = 0;
                    words_2[9] = 0;
                    words_2[10] = 0;
                    words_2[11] = 0;
                    words_2[12] = 0;
                    words_2[13] = 0;
                    words_2[14] = 0;
                    words_2[15] = 0;
                    if (lse_2[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_2[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8) * 32 + lh_2) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_2[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_2[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8 + 1) * 32 + lh_2) * 16)));
                    }
                    float den_2 = 0.0f;
                    float _sub_65;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_65) : "f"(lse_2[0]), "f"(m_2));
                    float _exp2_64 = approx_exp2_noftz(_sub_65);
                    float _add_63;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_63) : "f"(den_2), "f"(_exp2_64));
                    den_2 = _add_63;
                    float _sub_68;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_68) : "f"(lse_2[1]), "f"(m_2));
                    float _exp2_67 = approx_exp2_noftz(_sub_68);
                    float _add_66;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_66) : "f"(den_2), "f"(_exp2_67));
                    den_2 = _add_66;
                    alignas(8) float w_2[2];
                    float _sub_71;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_71) : "f"(lse_2[0]), "f"(m_2));
                    float _exp2_70 = approx_exp2_noftz(_sub_71);
                    float _fdiv_69 = __fdiv_rn(_exp2_70, den_2);
                    w_2[0] = _fdiv_69;
                    float _sub_74;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_74) : "f"(lse_2[1]), "f"(m_2));
                    float _exp2_73 = approx_exp2_noftz(_sub_74);
                    float _fdiv_72 = __fdiv_rn(_exp2_73, den_2);
                    w_2[1] = _fdiv_72;
                    acc_2[0] = __fmaf_rn(w_2[0], __uint_as_float(words_2[0] << 16), acc_2[0]);
                    acc_2[1] = __fmaf_rn(w_2[0], __uint_as_float(words_2[0] & 4294901760u), acc_2[1]);
                    acc_2[2] = __fmaf_rn(w_2[0], __uint_as_float(words_2[1] << 16), acc_2[2]);
                    acc_2[3] = __fmaf_rn(w_2[0], __uint_as_float(words_2[1] & 4294901760u), acc_2[3]);
                    acc_2[4] = __fmaf_rn(w_2[0], __uint_as_float(words_2[2] << 16), acc_2[4]);
                    acc_2[5] = __fmaf_rn(w_2[0], __uint_as_float(words_2[2] & 4294901760u), acc_2[5]);
                    acc_2[6] = __fmaf_rn(w_2[0], __uint_as_float(words_2[3] << 16), acc_2[6]);
                    acc_2[7] = __fmaf_rn(w_2[0], __uint_as_float(words_2[3] & 4294901760u), acc_2[7]);
                    acc_2[8] = __fmaf_rn(w_2[0], __uint_as_float(words_2[4] << 16), acc_2[8]);
                    acc_2[9] = __fmaf_rn(w_2[0], __uint_as_float(words_2[4] & 4294901760u), acc_2[9]);
                    acc_2[10] = __fmaf_rn(w_2[0], __uint_as_float(words_2[5] << 16), acc_2[10]);
                    acc_2[11] = __fmaf_rn(w_2[0], __uint_as_float(words_2[5] & 4294901760u), acc_2[11]);
                    acc_2[12] = __fmaf_rn(w_2[0], __uint_as_float(words_2[6] << 16), acc_2[12]);
                    acc_2[13] = __fmaf_rn(w_2[0], __uint_as_float(words_2[6] & 4294901760u), acc_2[13]);
                    acc_2[14] = __fmaf_rn(w_2[0], __uint_as_float(words_2[7] << 16), acc_2[14]);
                    acc_2[15] = __fmaf_rn(w_2[0], __uint_as_float(words_2[7] & 4294901760u), acc_2[15]);
                    acc_2[0] = __fmaf_rn(w_2[1], __uint_as_float(words_2[8] << 16), acc_2[0]);
                    acc_2[1] = __fmaf_rn(w_2[1], __uint_as_float(words_2[8] & 4294901760u), acc_2[1]);
                    acc_2[2] = __fmaf_rn(w_2[1], __uint_as_float(words_2[9] << 16), acc_2[2]);
                    acc_2[3] = __fmaf_rn(w_2[1], __uint_as_float(words_2[9] & 4294901760u), acc_2[3]);
                    acc_2[4] = __fmaf_rn(w_2[1], __uint_as_float(words_2[10] << 16), acc_2[4]);
                    acc_2[5] = __fmaf_rn(w_2[1], __uint_as_float(words_2[10] & 4294901760u), acc_2[5]);
                    acc_2[6] = __fmaf_rn(w_2[1], __uint_as_float(words_2[11] << 16), acc_2[6]);
                    acc_2[7] = __fmaf_rn(w_2[1], __uint_as_float(words_2[11] & 4294901760u), acc_2[7]);
                    acc_2[8] = __fmaf_rn(w_2[1], __uint_as_float(words_2[12] << 16), acc_2[8]);
                    acc_2[9] = __fmaf_rn(w_2[1], __uint_as_float(words_2[12] & 4294901760u), acc_2[9]);
                    acc_2[10] = __fmaf_rn(w_2[1], __uint_as_float(words_2[13] << 16), acc_2[10]);
                    acc_2[11] = __fmaf_rn(w_2[1], __uint_as_float(words_2[13] & 4294901760u), acc_2[11]);
                    acc_2[12] = __fmaf_rn(w_2[1], __uint_as_float(words_2[14] << 16), acc_2[12]);
                    acc_2[13] = __fmaf_rn(w_2[1], __uint_as_float(words_2[14] & 4294901760u), acc_2[13]);
                    acc_2[14] = __fmaf_rn(w_2[1], __uint_as_float(words_2[15] << 16), acc_2[14]);
                    acc_2[15] = __fmaf_rn(w_2[1], __uint_as_float(words_2[15] & 4294901760u), acc_2[15]);
                }
                alignas(8) unsigned int packed_o_2[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_2[_lp*2 + 0], acc_2[_lp*2+1 + 0]));
                    packed_o_2[_lp] = *(uint32_t*)&_bf2;
                }
                int head_2 = cta_rank % 2 * 64 + own * 32 + lh_2;
                reinterpret_cast<int4*>(O + ((token * 128 + head_2) * 512 + d0))[0] = reinterpret_cast<int4*>(packed_o_2)[0];
                reinterpret_cast<int4*>(O + ((token * 128 + head_2) * 512 + d0 + 8))[0] = reinterpret_cast<int4*>(packed_o_2 + (4))[0];
            }
            int lh_3 = 24 + (128 + lane_row) / 32;
            lh_3 = (768 + (128 + lane_row)) % 32;
            d0 = (768 + (128 + lane_row)) / 32 * 16;
            if (lh_3 < heads) {
                alignas(8) float lse_3[2];
                lse_3[0] = recv_l[lh_3];
                lse_3[1] = recv_l[32 + lh_3];
                float m_3 = -CUDART_INF_F;
                m_3 = max_noftz(m_3, lse_3[0]);
                m_3 = max_noftz(m_3, lse_3[1]);
                alignas(8) float acc_3[16];
                acc_3[0] = 0.0f;
                acc_3[1] = 0.0f;
                acc_3[2] = 0.0f;
                acc_3[3] = 0.0f;
                acc_3[4] = 0.0f;
                acc_3[5] = 0.0f;
                acc_3[6] = 0.0f;
                acc_3[7] = 0.0f;
                acc_3[8] = 0.0f;
                acc_3[9] = 0.0f;
                acc_3[10] = 0.0f;
                acc_3[11] = 0.0f;
                acc_3[12] = 0.0f;
                acc_3[13] = 0.0f;
                acc_3[14] = 0.0f;
                acc_3[15] = 0.0f;
                if (m_3 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_3[16];
                    words_3[0] = 0;
                    words_3[1] = 0;
                    words_3[2] = 0;
                    words_3[3] = 0;
                    words_3[4] = 0;
                    words_3[5] = 0;
                    words_3[6] = 0;
                    words_3[7] = 0;
                    if (lse_3[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0 / 8 * 32 + lh_3) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_3[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0 / 8 + 1) * 32 + lh_3) * 16)));
                    }
                    words_3[8] = 0;
                    words_3[9] = 0;
                    words_3[10] = 0;
                    words_3[11] = 0;
                    words_3[12] = 0;
                    words_3[13] = 0;
                    words_3[14] = 0;
                    words_3[15] = 0;
                    if (lse_3[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_3[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8) * 32 + lh_3) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_3[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_3[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0 / 8 + 1) * 32 + lh_3) * 16)));
                    }
                    float den_3 = 0.0f;
                    float _sub_77;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_77) : "f"(lse_3[0]), "f"(m_3));
                    float _exp2_76 = approx_exp2_noftz(_sub_77);
                    float _add_75;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_75) : "f"(den_3), "f"(_exp2_76));
                    den_3 = _add_75;
                    float _sub_80;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_80) : "f"(lse_3[1]), "f"(m_3));
                    float _exp2_79 = approx_exp2_noftz(_sub_80);
                    float _add_78;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_78) : "f"(den_3), "f"(_exp2_79));
                    den_3 = _add_78;
                    alignas(8) float w_3[2];
                    float _sub_83;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_83) : "f"(lse_3[0]), "f"(m_3));
                    float _exp2_82 = approx_exp2_noftz(_sub_83);
                    float _fdiv_81 = __fdiv_rn(_exp2_82, den_3);
                    w_3[0] = _fdiv_81;
                    float _sub_86;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_86) : "f"(lse_3[1]), "f"(m_3));
                    float _exp2_85 = approx_exp2_noftz(_sub_86);
                    float _fdiv_84 = __fdiv_rn(_exp2_85, den_3);
                    w_3[1] = _fdiv_84;
                    acc_3[0] = __fmaf_rn(w_3[0], __uint_as_float(words_3[0] << 16), acc_3[0]);
                    acc_3[1] = __fmaf_rn(w_3[0], __uint_as_float(words_3[0] & 4294901760u), acc_3[1]);
                    acc_3[2] = __fmaf_rn(w_3[0], __uint_as_float(words_3[1] << 16), acc_3[2]);
                    acc_3[3] = __fmaf_rn(w_3[0], __uint_as_float(words_3[1] & 4294901760u), acc_3[3]);
                    acc_3[4] = __fmaf_rn(w_3[0], __uint_as_float(words_3[2] << 16), acc_3[4]);
                    acc_3[5] = __fmaf_rn(w_3[0], __uint_as_float(words_3[2] & 4294901760u), acc_3[5]);
                    acc_3[6] = __fmaf_rn(w_3[0], __uint_as_float(words_3[3] << 16), acc_3[6]);
                    acc_3[7] = __fmaf_rn(w_3[0], __uint_as_float(words_3[3] & 4294901760u), acc_3[7]);
                    acc_3[8] = __fmaf_rn(w_3[0], __uint_as_float(words_3[4] << 16), acc_3[8]);
                    acc_3[9] = __fmaf_rn(w_3[0], __uint_as_float(words_3[4] & 4294901760u), acc_3[9]);
                    acc_3[10] = __fmaf_rn(w_3[0], __uint_as_float(words_3[5] << 16), acc_3[10]);
                    acc_3[11] = __fmaf_rn(w_3[0], __uint_as_float(words_3[5] & 4294901760u), acc_3[11]);
                    acc_3[12] = __fmaf_rn(w_3[0], __uint_as_float(words_3[6] << 16), acc_3[12]);
                    acc_3[13] = __fmaf_rn(w_3[0], __uint_as_float(words_3[6] & 4294901760u), acc_3[13]);
                    acc_3[14] = __fmaf_rn(w_3[0], __uint_as_float(words_3[7] << 16), acc_3[14]);
                    acc_3[15] = __fmaf_rn(w_3[0], __uint_as_float(words_3[7] & 4294901760u), acc_3[15]);
                    acc_3[0] = __fmaf_rn(w_3[1], __uint_as_float(words_3[8] << 16), acc_3[0]);
                    acc_3[1] = __fmaf_rn(w_3[1], __uint_as_float(words_3[8] & 4294901760u), acc_3[1]);
                    acc_3[2] = __fmaf_rn(w_3[1], __uint_as_float(words_3[9] << 16), acc_3[2]);
                    acc_3[3] = __fmaf_rn(w_3[1], __uint_as_float(words_3[9] & 4294901760u), acc_3[3]);
                    acc_3[4] = __fmaf_rn(w_3[1], __uint_as_float(words_3[10] << 16), acc_3[4]);
                    acc_3[5] = __fmaf_rn(w_3[1], __uint_as_float(words_3[10] & 4294901760u), acc_3[5]);
                    acc_3[6] = __fmaf_rn(w_3[1], __uint_as_float(words_3[11] << 16), acc_3[6]);
                    acc_3[7] = __fmaf_rn(w_3[1], __uint_as_float(words_3[11] & 4294901760u), acc_3[7]);
                    acc_3[8] = __fmaf_rn(w_3[1], __uint_as_float(words_3[12] << 16), acc_3[8]);
                    acc_3[9] = __fmaf_rn(w_3[1], __uint_as_float(words_3[12] & 4294901760u), acc_3[9]);
                    acc_3[10] = __fmaf_rn(w_3[1], __uint_as_float(words_3[13] << 16), acc_3[10]);
                    acc_3[11] = __fmaf_rn(w_3[1], __uint_as_float(words_3[13] & 4294901760u), acc_3[11]);
                    acc_3[12] = __fmaf_rn(w_3[1], __uint_as_float(words_3[14] << 16), acc_3[12]);
                    acc_3[13] = __fmaf_rn(w_3[1], __uint_as_float(words_3[14] & 4294901760u), acc_3[13]);
                    acc_3[14] = __fmaf_rn(w_3[1], __uint_as_float(words_3[15] << 16), acc_3[14]);
                    acc_3[15] = __fmaf_rn(w_3[1], __uint_as_float(words_3[15] & 4294901760u), acc_3[15]);
                }
                alignas(8) unsigned int packed_o_3[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_3[_lp*2 + 0], acc_3[_lp*2+1 + 0]));
                    packed_o_3[_lp] = *(uint32_t*)&_bf2;
                }
                int head_3 = cta_rank % 2 * 64 + own * 32 + lh_3;
                reinterpret_cast<int4*>(O + ((token * 128 + head_3) * 512 + d0))[0] = reinterpret_cast<int4*>(packed_o_3)[0];
                reinterpret_cast<int4*>(O + ((token * 128 + head_3) * 512 + d0 + 8))[0] = reinterpret_cast<int4*>(packed_o_3 + (4))[0];
            }
        }
    }
    // ---- Role: correction_wg ----
    if (warp >= 4 && warp <= 7) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 168;");
        { // correction_wg_main
            const int lane_row_1 = warp % 4 * 32 + lane;
            const int head_row_1 = lane_row_1 % 64;
            const int token_half_1 = lane_row_1 / 64;
            const int tmem_lanes_1 = warp % 4 * 32 << 16;
            int item_1 = blockIdx.x / 2;
            int piece_item_1 = ((item_1 - num_whole) > (0) ? (item_1 - num_whole) : (0));
            int token_1 = ((item_1 < num_whole) ? item_1 : num_whole + piece_item_1 / num_splits);
            int split_1 = ((item_1 < num_whole) ? -1 : piece_item_1 % num_splits);
            int topk_tiles_1 = (topk + 127) / 128;
            int steps_1 = ((item_1 < num_whole) ? topk_tiles_1 : (topk_tiles_1 + num_splits - 1) / num_splits);
            int _max_0_1 = ((split_1) > (0) ? (split_1) : (0));
            int tile0_1 = _max_0_1 * steps_1;
            int request_1 = token_1 / seq_q;
            int _min_1_1 = ((seq_lens_kv[request_1] - (seq_q - 1 - (token_1 - request_1 * seq_q))) < (topk) ? (seq_lens_kv[request_1] - (seq_q - 1 - (token_1 - request_1 * seq_q))) : (topk));
            int valid_1 = ((_min_1_1) > (0) ? (_min_1_1) : (0));
            int _min_2_1 = (((valid_1 + 127) / 128 - tile0_1) < (steps_1) ? ((valid_1 + 127) / 128 - tile0_1) : (steps_1));
            int count_1 = ((_min_2_1) > (0) ? (_min_2_1) : (0));
            #pragma unroll 1
            for (int step_1 = 0; step_1 < count_1; step_1++) {
                int _stage_scale_full = (int)((unsigned int)step_1 % 2);
                int _parity_scale_full = (int)((unsigned int)step_1 / 2 % 2);
                mbarrier_wait(scale_full_addr + (_stage_scale_full) * 8, _parity_scale_full);
                float factor_1 = 1.0f;
                if (step_1 >= 1) {
                    factor_1 = smem_scale[step_1 % 2 * 128 + lane_row_1];
                }
                int rescale = __any_sync(0xFFFFFFFF, factor_1 < 1.0f);
                if (step_1 >= 1) {
                    int _parity_o_full = (int)((unsigned int)step_1 % 2) ^ 1;
                    mbarrier_wait(o_full_addr, _parity_o_full);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (rescale != 0) {
                        alignas(8) float o_cols_4[32];
                        unsigned int o_addr_0 = taddr + (unsigned int)(256 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_4[0]), "=f"(o_cols_4[1]), "=f"(o_cols_4[2]), "=f"(o_cols_4[3]), "=f"(o_cols_4[4]), "=f"(o_cols_4[5]), "=f"(o_cols_4[6]), "=f"(o_cols_4[7]), "=f"(o_cols_4[8]), "=f"(o_cols_4[9]), "=f"(o_cols_4[10]), "=f"(o_cols_4[11]), "=f"(o_cols_4[12]), "=f"(o_cols_4[13]), "=f"(o_cols_4[14]), "=f"(o_cols_4[15]), "=f"(o_cols_4[16]), "=f"(o_cols_4[17]), "=f"(o_cols_4[18]), "=f"(o_cols_4[19]), "=f"(o_cols_4[20]), "=f"(o_cols_4[21]), "=f"(o_cols_4[22]), "=f"(o_cols_4[23]), "=f"(o_cols_4[24]), "=f"(o_cols_4[25]), "=f"(o_cols_4[26]), "=f"(o_cols_4[27]), "=f"(o_cols_4[28]), "=f"(o_cols_4[29]), "=f"(o_cols_4[30]), "=f"(o_cols_4[31])
                            : "r"(o_addr_0));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_3 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_4)[_ls], _scale2_3);
                        tmem_st_x32_f32(o_addr_0, o_cols_4);
                        alignas(8) float o_cols_5[32];
                        unsigned int o_addr_1 = taddr + (unsigned int)(288 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_5[0]), "=f"(o_cols_5[1]), "=f"(o_cols_5[2]), "=f"(o_cols_5[3]), "=f"(o_cols_5[4]), "=f"(o_cols_5[5]), "=f"(o_cols_5[6]), "=f"(o_cols_5[7]), "=f"(o_cols_5[8]), "=f"(o_cols_5[9]), "=f"(o_cols_5[10]), "=f"(o_cols_5[11]), "=f"(o_cols_5[12]), "=f"(o_cols_5[13]), "=f"(o_cols_5[14]), "=f"(o_cols_5[15]), "=f"(o_cols_5[16]), "=f"(o_cols_5[17]), "=f"(o_cols_5[18]), "=f"(o_cols_5[19]), "=f"(o_cols_5[20]), "=f"(o_cols_5[21]), "=f"(o_cols_5[22]), "=f"(o_cols_5[23]), "=f"(o_cols_5[24]), "=f"(o_cols_5[25]), "=f"(o_cols_5[26]), "=f"(o_cols_5[27]), "=f"(o_cols_5[28]), "=f"(o_cols_5[29]), "=f"(o_cols_5[30]), "=f"(o_cols_5[31])
                            : "r"(o_addr_1));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_4 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_5)[_ls], _scale2_4);
                        tmem_st_x32_f32(o_addr_1, o_cols_5);
                        alignas(8) float o_cols_6[32];
                        unsigned int o_addr_2 = taddr + (unsigned int)(320 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_6[0]), "=f"(o_cols_6[1]), "=f"(o_cols_6[2]), "=f"(o_cols_6[3]), "=f"(o_cols_6[4]), "=f"(o_cols_6[5]), "=f"(o_cols_6[6]), "=f"(o_cols_6[7]), "=f"(o_cols_6[8]), "=f"(o_cols_6[9]), "=f"(o_cols_6[10]), "=f"(o_cols_6[11]), "=f"(o_cols_6[12]), "=f"(o_cols_6[13]), "=f"(o_cols_6[14]), "=f"(o_cols_6[15]), "=f"(o_cols_6[16]), "=f"(o_cols_6[17]), "=f"(o_cols_6[18]), "=f"(o_cols_6[19]), "=f"(o_cols_6[20]), "=f"(o_cols_6[21]), "=f"(o_cols_6[22]), "=f"(o_cols_6[23]), "=f"(o_cols_6[24]), "=f"(o_cols_6[25]), "=f"(o_cols_6[26]), "=f"(o_cols_6[27]), "=f"(o_cols_6[28]), "=f"(o_cols_6[29]), "=f"(o_cols_6[30]), "=f"(o_cols_6[31])
                            : "r"(o_addr_2));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_5 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_6)[_ls], _scale2_5);
                        tmem_st_x32_f32(o_addr_2, o_cols_6);
                        alignas(8) float o_cols_7[32];
                        unsigned int o_addr_3 = taddr + (unsigned int)(352 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_7[0]), "=f"(o_cols_7[1]), "=f"(o_cols_7[2]), "=f"(o_cols_7[3]), "=f"(o_cols_7[4]), "=f"(o_cols_7[5]), "=f"(o_cols_7[6]), "=f"(o_cols_7[7]), "=f"(o_cols_7[8]), "=f"(o_cols_7[9]), "=f"(o_cols_7[10]), "=f"(o_cols_7[11]), "=f"(o_cols_7[12]), "=f"(o_cols_7[13]), "=f"(o_cols_7[14]), "=f"(o_cols_7[15]), "=f"(o_cols_7[16]), "=f"(o_cols_7[17]), "=f"(o_cols_7[18]), "=f"(o_cols_7[19]), "=f"(o_cols_7[20]), "=f"(o_cols_7[21]), "=f"(o_cols_7[22]), "=f"(o_cols_7[23]), "=f"(o_cols_7[24]), "=f"(o_cols_7[25]), "=f"(o_cols_7[26]), "=f"(o_cols_7[27]), "=f"(o_cols_7[28]), "=f"(o_cols_7[29]), "=f"(o_cols_7[30]), "=f"(o_cols_7[31])
                            : "r"(o_addr_3));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_6 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_7)[_ls], _scale2_6);
                        tmem_st_x32_f32(o_addr_3, o_cols_7);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(o_ready_addr), "r"(cta_rank - cta_rank % 2) : "memory");
                if (step_1 >= 1) {
                    int _parity_o_full_1 = (int)((unsigned int)step_1 % 2) ^ 1;
                    mbarrier_wait(o_full_addr + 8, _parity_o_full_1);
                    asm volatile("tcgen05.fence::after_thread_sync;");
                    if (rescale != 0) {
                        alignas(8) float o_cols_8[32];
                        unsigned int o_addr_4 = taddr + (unsigned int)(384 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_8[0]), "=f"(o_cols_8[1]), "=f"(o_cols_8[2]), "=f"(o_cols_8[3]), "=f"(o_cols_8[4]), "=f"(o_cols_8[5]), "=f"(o_cols_8[6]), "=f"(o_cols_8[7]), "=f"(o_cols_8[8]), "=f"(o_cols_8[9]), "=f"(o_cols_8[10]), "=f"(o_cols_8[11]), "=f"(o_cols_8[12]), "=f"(o_cols_8[13]), "=f"(o_cols_8[14]), "=f"(o_cols_8[15]), "=f"(o_cols_8[16]), "=f"(o_cols_8[17]), "=f"(o_cols_8[18]), "=f"(o_cols_8[19]), "=f"(o_cols_8[20]), "=f"(o_cols_8[21]), "=f"(o_cols_8[22]), "=f"(o_cols_8[23]), "=f"(o_cols_8[24]), "=f"(o_cols_8[25]), "=f"(o_cols_8[26]), "=f"(o_cols_8[27]), "=f"(o_cols_8[28]), "=f"(o_cols_8[29]), "=f"(o_cols_8[30]), "=f"(o_cols_8[31])
                            : "r"(o_addr_4));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_7 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_8)[_ls], _scale2_7);
                        tmem_st_x32_f32(o_addr_4, o_cols_8);
                        alignas(8) float o_cols_9[32];
                        unsigned int o_addr_5 = taddr + (unsigned int)(416 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_9[0]), "=f"(o_cols_9[1]), "=f"(o_cols_9[2]), "=f"(o_cols_9[3]), "=f"(o_cols_9[4]), "=f"(o_cols_9[5]), "=f"(o_cols_9[6]), "=f"(o_cols_9[7]), "=f"(o_cols_9[8]), "=f"(o_cols_9[9]), "=f"(o_cols_9[10]), "=f"(o_cols_9[11]), "=f"(o_cols_9[12]), "=f"(o_cols_9[13]), "=f"(o_cols_9[14]), "=f"(o_cols_9[15]), "=f"(o_cols_9[16]), "=f"(o_cols_9[17]), "=f"(o_cols_9[18]), "=f"(o_cols_9[19]), "=f"(o_cols_9[20]), "=f"(o_cols_9[21]), "=f"(o_cols_9[22]), "=f"(o_cols_9[23]), "=f"(o_cols_9[24]), "=f"(o_cols_9[25]), "=f"(o_cols_9[26]), "=f"(o_cols_9[27]), "=f"(o_cols_9[28]), "=f"(o_cols_9[29]), "=f"(o_cols_9[30]), "=f"(o_cols_9[31])
                            : "r"(o_addr_5));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_8 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_9)[_ls], _scale2_8);
                        tmem_st_x32_f32(o_addr_5, o_cols_9);
                        alignas(8) float o_cols_10[32];
                        unsigned int o_addr_6 = taddr + (unsigned int)(448 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_10[0]), "=f"(o_cols_10[1]), "=f"(o_cols_10[2]), "=f"(o_cols_10[3]), "=f"(o_cols_10[4]), "=f"(o_cols_10[5]), "=f"(o_cols_10[6]), "=f"(o_cols_10[7]), "=f"(o_cols_10[8]), "=f"(o_cols_10[9]), "=f"(o_cols_10[10]), "=f"(o_cols_10[11]), "=f"(o_cols_10[12]), "=f"(o_cols_10[13]), "=f"(o_cols_10[14]), "=f"(o_cols_10[15]), "=f"(o_cols_10[16]), "=f"(o_cols_10[17]), "=f"(o_cols_10[18]), "=f"(o_cols_10[19]), "=f"(o_cols_10[20]), "=f"(o_cols_10[21]), "=f"(o_cols_10[22]), "=f"(o_cols_10[23]), "=f"(o_cols_10[24]), "=f"(o_cols_10[25]), "=f"(o_cols_10[26]), "=f"(o_cols_10[27]), "=f"(o_cols_10[28]), "=f"(o_cols_10[29]), "=f"(o_cols_10[30]), "=f"(o_cols_10[31])
                            : "r"(o_addr_6));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_9 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_10)[_ls], _scale2_9);
                        tmem_st_x32_f32(o_addr_6, o_cols_10);
                        alignas(8) float o_cols_11[32];
                        unsigned int o_addr_7 = taddr + (unsigned int)(480 + tmem_lanes_1);
                        asm volatile(
                            "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                            " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                            : "=f"(o_cols_11[0]), "=f"(o_cols_11[1]), "=f"(o_cols_11[2]), "=f"(o_cols_11[3]), "=f"(o_cols_11[4]), "=f"(o_cols_11[5]), "=f"(o_cols_11[6]), "=f"(o_cols_11[7]), "=f"(o_cols_11[8]), "=f"(o_cols_11[9]), "=f"(o_cols_11[10]), "=f"(o_cols_11[11]), "=f"(o_cols_11[12]), "=f"(o_cols_11[13]), "=f"(o_cols_11[14]), "=f"(o_cols_11[15]), "=f"(o_cols_11[16]), "=f"(o_cols_11[17]), "=f"(o_cols_11[18]), "=f"(o_cols_11[19]), "=f"(o_cols_11[20]), "=f"(o_cols_11[21]), "=f"(o_cols_11[22]), "=f"(o_cols_11[23]), "=f"(o_cols_11[24]), "=f"(o_cols_11[25]), "=f"(o_cols_11[26]), "=f"(o_cols_11[27]), "=f"(o_cols_11[28]), "=f"(o_cols_11[29]), "=f"(o_cols_11[30]), "=f"(o_cols_11[31])
                            : "r"(o_addr_7));
                        asm volatile("tcgen05.wait::ld.sync.aligned;");
                        const float2 _scale2_10 = {factor_1, factor_1};
                        #pragma unroll
                        for (int _ls = 0; _ls < 16; _ls++)
                            mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_11)[_ls], _scale2_10);
                        tmem_st_x32_f32(o_addr_7, o_cols_11);
                        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
                    }
                }
                asm volatile("tcgen05.fence::before_thread_sync;");
                asm volatile(
                    "{\n\t"
                    ".reg .b32 remAddr32;\n\t"
                    "mapa.shared::cluster.u32 remAddr32, %0, %1;\n\t"
                    "mbarrier.arrive.release.cta.shared::cluster.b64 _, [remAddr32];\n\t"
                    "}"
                    :: "r"(o_ready_addr + 8), "r"(cta_rank - cta_rank % 2) : "memory");
            }
            mbarrier_wait(sum_full_addr, 0);
            float total_1 = smem_sum[lane_row_1] + smem_sum[lane_row_1 ^ 64];
            float inv_1 = 0.0f;
            if (total_1 > 0.0f) {
                float _rcp_11 = approx_rcp(total_1);
                inv_1 = _rcp_11;
            }
            int head_4 = cta_rank % 2 * 64 + head_row_1;
            if (count_1 > 0) {
                int last_pv = 0;
                last_pv += count_1 - 1;
                int _parity_o_full_2 = (int)((unsigned int)last_pv % 2);
                mbarrier_wait(o_full_addr, _parity_o_full_2);
                int _parity_o_full_3 = (int)((unsigned int)last_pv % 2);
                mbarrier_wait(o_full_addr + 8, _parity_o_full_3);
            }
            asm volatile("tcgen05.fence::before_thread_sync;");
            asm volatile("barrier.sync 2, 256;" ::: "memory");
            asm volatile("tcgen05.fence::after_thread_sync;");
            mbarrier_wait_cluster_hint(ring_free_addr, 0, 10000000);
            if (count_1 > 0) {
                int owner_1 = head_row_1 / 32 * 2 + cta_rank % 2;
                alignas(8) float o_cols_12[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_12[0]), "=f"(o_cols_12[1]), "=f"(o_cols_12[2]), "=f"(o_cols_12[3]), "=f"(o_cols_12[4]), "=f"(o_cols_12[5]), "=f"(o_cols_12[6]), "=f"(o_cols_12[7]), "=f"(o_cols_12[8]), "=f"(o_cols_12[9]), "=f"(o_cols_12[10]), "=f"(o_cols_12[11]), "=f"(o_cols_12[12]), "=f"(o_cols_12[13]), "=f"(o_cols_12[14]), "=f"(o_cols_12[15]), "=f"(o_cols_12[16]), "=f"(o_cols_12[17]), "=f"(o_cols_12[18]), "=f"(o_cols_12[19]), "=f"(o_cols_12[20]), "=f"(o_cols_12[21]), "=f"(o_cols_12[22]), "=f"(o_cols_12[23]), "=f"(o_cols_12[24]), "=f"(o_cols_12[25]), "=f"(o_cols_12[26]), "=f"(o_cols_12[27]), "=f"(o_cols_12[28]), "=f"(o_cols_12[29]), "=f"(o_cols_12[30]), "=f"(o_cols_12[31])
                    : "r"(taddr + (unsigned int)(256 + tmem_lanes_1)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_12 = {inv_1, inv_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_12)[_ls], _scale2_12);
                alignas(8) unsigned int packed_4[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_12[_lp*2 + 0], o_cols_12[_lp*2+1 + 0]));
                    packed_4[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_16;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_16) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_13;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_13) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_16), "r"(packed_4[0]), "r"(packed_4[1]), "r"(packed_4[2]), "r"(packed_4[3]), "r"(_mbar_peer_13) : "memory");
                uint32_t dst_piece_17;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_17) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 1) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_14;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_14) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_17), "r"(packed_4[4]), "r"(packed_4[5]), "r"(packed_4[6]), "r"(packed_4[7]), "r"(_mbar_peer_14) : "memory");
                uint32_t dst_piece_18;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_18) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 2) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_15;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_15) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_18), "r"(packed_4[8]), "r"(packed_4[9]), "r"(packed_4[10]), "r"(packed_4[11]), "r"(_mbar_peer_15) : "memory");
                uint32_t dst_piece_19;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_19) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 3) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_16;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_16) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_19), "r"(packed_4[12]), "r"(packed_4[13]), "r"(packed_4[14]), "r"(packed_4[15]), "r"(_mbar_peer_16) : "memory");
                alignas(8) float o_cols_13[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_13[0]), "=f"(o_cols_13[1]), "=f"(o_cols_13[2]), "=f"(o_cols_13[3]), "=f"(o_cols_13[4]), "=f"(o_cols_13[5]), "=f"(o_cols_13[6]), "=f"(o_cols_13[7]), "=f"(o_cols_13[8]), "=f"(o_cols_13[9]), "=f"(o_cols_13[10]), "=f"(o_cols_13[11]), "=f"(o_cols_13[12]), "=f"(o_cols_13[13]), "=f"(o_cols_13[14]), "=f"(o_cols_13[15]), "=f"(o_cols_13[16]), "=f"(o_cols_13[17]), "=f"(o_cols_13[18]), "=f"(o_cols_13[19]), "=f"(o_cols_13[20]), "=f"(o_cols_13[21]), "=f"(o_cols_13[22]), "=f"(o_cols_13[23]), "=f"(o_cols_13[24]), "=f"(o_cols_13[25]), "=f"(o_cols_13[26]), "=f"(o_cols_13[27]), "=f"(o_cols_13[28]), "=f"(o_cols_13[29]), "=f"(o_cols_13[30]), "=f"(o_cols_13[31])
                    : "r"(taddr + (unsigned int)(288 + tmem_lanes_1)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_17 = {inv_1, inv_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_13)[_ls], _scale2_17);
                alignas(8) unsigned int packed_5[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_13[_lp*2 + 0], o_cols_13[_lp*2+1 + 0]));
                    packed_5[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_20;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_20) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 4) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_18;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_18) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_20), "r"(packed_5[0]), "r"(packed_5[1]), "r"(packed_5[2]), "r"(packed_5[3]), "r"(_mbar_peer_18) : "memory");
                uint32_t dst_piece_21;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_21) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 4 + 1) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_19;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_19) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_21), "r"(packed_5[4]), "r"(packed_5[5]), "r"(packed_5[6]), "r"(packed_5[7]), "r"(_mbar_peer_19) : "memory");
                uint32_t dst_piece_22;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_22) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 4 + 2) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_20;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_20) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_22), "r"(packed_5[8]), "r"(packed_5[9]), "r"(packed_5[10]), "r"(packed_5[11]), "r"(_mbar_peer_20) : "memory");
                uint32_t dst_piece_23;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_23) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 4 + 3) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_21;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_21) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_23), "r"(packed_5[12]), "r"(packed_5[13]), "r"(packed_5[14]), "r"(packed_5[15]), "r"(_mbar_peer_21) : "memory");
                alignas(8) float o_cols_14[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_14[0]), "=f"(o_cols_14[1]), "=f"(o_cols_14[2]), "=f"(o_cols_14[3]), "=f"(o_cols_14[4]), "=f"(o_cols_14[5]), "=f"(o_cols_14[6]), "=f"(o_cols_14[7]), "=f"(o_cols_14[8]), "=f"(o_cols_14[9]), "=f"(o_cols_14[10]), "=f"(o_cols_14[11]), "=f"(o_cols_14[12]), "=f"(o_cols_14[13]), "=f"(o_cols_14[14]), "=f"(o_cols_14[15]), "=f"(o_cols_14[16]), "=f"(o_cols_14[17]), "=f"(o_cols_14[18]), "=f"(o_cols_14[19]), "=f"(o_cols_14[20]), "=f"(o_cols_14[21]), "=f"(o_cols_14[22]), "=f"(o_cols_14[23]), "=f"(o_cols_14[24]), "=f"(o_cols_14[25]), "=f"(o_cols_14[26]), "=f"(o_cols_14[27]), "=f"(o_cols_14[28]), "=f"(o_cols_14[29]), "=f"(o_cols_14[30]), "=f"(o_cols_14[31])
                    : "r"(taddr + (unsigned int)(320 + tmem_lanes_1)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_22 = {inv_1, inv_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_14)[_ls], _scale2_22);
                alignas(8) unsigned int packed_6[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_14[_lp*2 + 0], o_cols_14[_lp*2+1 + 0]));
                    packed_6[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_24;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_24) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 8) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_23;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_23) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_24), "r"(packed_6[0]), "r"(packed_6[1]), "r"(packed_6[2]), "r"(packed_6[3]), "r"(_mbar_peer_23) : "memory");
                uint32_t dst_piece_25;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_25) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 8 + 1) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_24;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_24) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_25), "r"(packed_6[4]), "r"(packed_6[5]), "r"(packed_6[6]), "r"(packed_6[7]), "r"(_mbar_peer_24) : "memory");
                uint32_t dst_piece_26;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_26) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 8 + 2) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_25;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_25) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_26), "r"(packed_6[8]), "r"(packed_6[9]), "r"(packed_6[10]), "r"(packed_6[11]), "r"(_mbar_peer_25) : "memory");
                uint32_t dst_piece_27;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_27) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 8 + 3) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_26;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_26) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_27), "r"(packed_6[12]), "r"(packed_6[13]), "r"(packed_6[14]), "r"(packed_6[15]), "r"(_mbar_peer_26) : "memory");
                alignas(8) float o_cols_15[32];
                asm volatile(
                    "tcgen05.ld.sync.aligned.32x32b.x32.b32"
                    " {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
                    : "=f"(o_cols_15[0]), "=f"(o_cols_15[1]), "=f"(o_cols_15[2]), "=f"(o_cols_15[3]), "=f"(o_cols_15[4]), "=f"(o_cols_15[5]), "=f"(o_cols_15[6]), "=f"(o_cols_15[7]), "=f"(o_cols_15[8]), "=f"(o_cols_15[9]), "=f"(o_cols_15[10]), "=f"(o_cols_15[11]), "=f"(o_cols_15[12]), "=f"(o_cols_15[13]), "=f"(o_cols_15[14]), "=f"(o_cols_15[15]), "=f"(o_cols_15[16]), "=f"(o_cols_15[17]), "=f"(o_cols_15[18]), "=f"(o_cols_15[19]), "=f"(o_cols_15[20]), "=f"(o_cols_15[21]), "=f"(o_cols_15[22]), "=f"(o_cols_15[23]), "=f"(o_cols_15[24]), "=f"(o_cols_15[25]), "=f"(o_cols_15[26]), "=f"(o_cols_15[27]), "=f"(o_cols_15[28]), "=f"(o_cols_15[29]), "=f"(o_cols_15[30]), "=f"(o_cols_15[31])
                    : "r"(taddr + (unsigned int)(352 + tmem_lanes_1)));
                asm volatile("tcgen05.wait::ld.sync.aligned;");
                const float2 _scale2_27 = {inv_1, inv_1};
                #pragma unroll
                for (int _ls = 0; _ls < 16; _ls++)
                    mul_f32x2_noftz_inplace(&reinterpret_cast<float2*>(o_cols_15)[_ls], _scale2_27);
                alignas(8) unsigned int packed_7[16];
                #pragma unroll
                for (int _lp = 0; _lp < 16; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(o_cols_15[_lp*2 + 0], o_cols_15[_lp*2+1 + 0]));
                    packed_7[_lp] = *(uint32_t*)&_bf2;
                }
                uint32_t dst_piece_28;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_28) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 12) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_28;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_28) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_28), "r"(packed_7[0]), "r"(packed_7[1]), "r"(packed_7[2]), "r"(packed_7[3]), "r"(_mbar_peer_28) : "memory");
                uint32_t dst_piece_29;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_29) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 12 + 1) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_29;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_29) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_29), "r"(packed_7[4]), "r"(packed_7[5]), "r"(packed_7[6]), "r"(packed_7[7]), "r"(_mbar_peer_29) : "memory");
                uint32_t dst_piece_30;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_30) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 12 + 2) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_30;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_30) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_30), "r"(packed_7[8]), "r"(packed_7[9]), "r"(packed_7[10]), "r"(packed_7[11]), "r"(_mbar_peer_30) : "memory");
                uint32_t dst_piece_31;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(dst_piece_31) : "r"(recv_o_addr + (unsigned int)(((split_1 * 64 + 16 * token_half_1 + 12 + 3) * 32 + head_row_1 % 32) * 16)), "r"(owner_1));
                uint32_t _mbar_peer_31;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_31) : "r"(red_full_addr), "r"(owner_1));
                asm volatile(
                    "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                    :: "r"(dst_piece_31), "r"(packed_7[12]), "r"(packed_7[13]), "r"(packed_7[14]), "r"(packed_7[15]), "r"(_mbar_peer_31) : "memory");
            }
            if (token_half_1 == 0) {
                float lse_dsm = -CUDART_INF_F;
                if (total_1 > 0.0f) {
                    float _log2_32;
                    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(_log2_32) : "f"(total_1));
                    lse_dsm = smem_max[lane_row_1] * scale_log2 + _log2_32 - 4.807355f;
                }
                int lse_owner = head_row_1 / 32 * 2 + cta_rank % 2;
                uint32_t _cluster_mapa_33;
                asm volatile(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_cluster_mapa_33) : "r"(recv_l_addr + (unsigned int)((split_1 * 32 + head_row_1 % 32) * 4)), "r"(lse_owner));
                uint32_t _mbar_peer_34;
                asm(
                    "mapa.shared::cluster.u32 %0, %1, %2;"
                    : "=r"(_mbar_peer_34) : "r"(red_full_addr), "r"(lse_owner));
                asm volatile(
                    "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                    :: "r"(_cluster_mapa_33), "f"(lse_dsm), "r"(_mbar_peer_34) : "memory");
            }
            int own_1 = cta_rank / 2;
            int heads_1 = ((32) < (64 - own_1 * 32) ? (32) : (64 - own_1 * 32));
            int tiles_1 = (valid_1 + 127) / 128;
            int live_1 = (((tiles_1 + steps_1 - 1) / steps_1) < (2) ? ((tiles_1 + steps_1 - 1) / steps_1) : (2));
            if (warp == 4) {
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(red_full_addr, heads_1 * (8 + live_1 * 1024));
                }
            }
            mbarrier_wait_cluster_hint(red_full_addr, 0, 10000000);
            int d0_1 = lane_row_1 % 32 * 16;
            int lh_4 = lane_row_1 / 32;
            lh_4 = lane_row_1 % 32;
            d0_1 = lane_row_1 / 32 * 16;
            if (lh_4 < heads_1) {
                alignas(8) float lse_4[2];
                lse_4[0] = recv_l[lh_4];
                lse_4[1] = recv_l[32 + lh_4];
                float m_4 = -CUDART_INF_F;
                m_4 = max_noftz(m_4, lse_4[0]);
                m_4 = max_noftz(m_4, lse_4[1]);
                alignas(8) float acc_4[16];
                acc_4[0] = 0.0f;
                acc_4[1] = 0.0f;
                acc_4[2] = 0.0f;
                acc_4[3] = 0.0f;
                acc_4[4] = 0.0f;
                acc_4[5] = 0.0f;
                acc_4[6] = 0.0f;
                acc_4[7] = 0.0f;
                acc_4[8] = 0.0f;
                acc_4[9] = 0.0f;
                acc_4[10] = 0.0f;
                acc_4[11] = 0.0f;
                acc_4[12] = 0.0f;
                acc_4[13] = 0.0f;
                acc_4[14] = 0.0f;
                acc_4[15] = 0.0f;
                if (m_4 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_4[16];
                    words_4[0] = 0;
                    words_4[1] = 0;
                    words_4[2] = 0;
                    words_4[3] = 0;
                    words_4[4] = 0;
                    words_4[5] = 0;
                    words_4[6] = 0;
                    words_4[7] = 0;
                    if (lse_4[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0_1 / 8 * 32 + lh_4) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_4[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0_1 / 8 + 1) * 32 + lh_4) * 16)));
                    }
                    words_4[8] = 0;
                    words_4[9] = 0;
                    words_4[10] = 0;
                    words_4[11] = 0;
                    words_4[12] = 0;
                    words_4[13] = 0;
                    words_4[14] = 0;
                    words_4[15] = 0;
                    if (lse_4[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_4[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8) * 32 + lh_4) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_4[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_4[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8 + 1) * 32 + lh_4) * 16)));
                    }
                    float den_4 = 0.0f;
                    float _sub_37;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_37) : "f"(lse_4[0]), "f"(m_4));
                    float _exp2_36 = approx_exp2_noftz(_sub_37);
                    float _add_35;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_35) : "f"(den_4), "f"(_exp2_36));
                    den_4 = _add_35;
                    float _sub_40;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_40) : "f"(lse_4[1]), "f"(m_4));
                    float _exp2_39 = approx_exp2_noftz(_sub_40);
                    float _add_38;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_38) : "f"(den_4), "f"(_exp2_39));
                    den_4 = _add_38;
                    alignas(8) float w_4[2];
                    float _sub_43;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_43) : "f"(lse_4[0]), "f"(m_4));
                    float _exp2_42 = approx_exp2_noftz(_sub_43);
                    float _fdiv_41 = __fdiv_rn(_exp2_42, den_4);
                    w_4[0] = _fdiv_41;
                    float _sub_46;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_46) : "f"(lse_4[1]), "f"(m_4));
                    float _exp2_45 = approx_exp2_noftz(_sub_46);
                    float _fdiv_44 = __fdiv_rn(_exp2_45, den_4);
                    w_4[1] = _fdiv_44;
                    acc_4[0] = __fmaf_rn(w_4[0], __uint_as_float(words_4[0] << 16), acc_4[0]);
                    acc_4[1] = __fmaf_rn(w_4[0], __uint_as_float(words_4[0] & 4294901760u), acc_4[1]);
                    acc_4[2] = __fmaf_rn(w_4[0], __uint_as_float(words_4[1] << 16), acc_4[2]);
                    acc_4[3] = __fmaf_rn(w_4[0], __uint_as_float(words_4[1] & 4294901760u), acc_4[3]);
                    acc_4[4] = __fmaf_rn(w_4[0], __uint_as_float(words_4[2] << 16), acc_4[4]);
                    acc_4[5] = __fmaf_rn(w_4[0], __uint_as_float(words_4[2] & 4294901760u), acc_4[5]);
                    acc_4[6] = __fmaf_rn(w_4[0], __uint_as_float(words_4[3] << 16), acc_4[6]);
                    acc_4[7] = __fmaf_rn(w_4[0], __uint_as_float(words_4[3] & 4294901760u), acc_4[7]);
                    acc_4[8] = __fmaf_rn(w_4[0], __uint_as_float(words_4[4] << 16), acc_4[8]);
                    acc_4[9] = __fmaf_rn(w_4[0], __uint_as_float(words_4[4] & 4294901760u), acc_4[9]);
                    acc_4[10] = __fmaf_rn(w_4[0], __uint_as_float(words_4[5] << 16), acc_4[10]);
                    acc_4[11] = __fmaf_rn(w_4[0], __uint_as_float(words_4[5] & 4294901760u), acc_4[11]);
                    acc_4[12] = __fmaf_rn(w_4[0], __uint_as_float(words_4[6] << 16), acc_4[12]);
                    acc_4[13] = __fmaf_rn(w_4[0], __uint_as_float(words_4[6] & 4294901760u), acc_4[13]);
                    acc_4[14] = __fmaf_rn(w_4[0], __uint_as_float(words_4[7] << 16), acc_4[14]);
                    acc_4[15] = __fmaf_rn(w_4[0], __uint_as_float(words_4[7] & 4294901760u), acc_4[15]);
                    acc_4[0] = __fmaf_rn(w_4[1], __uint_as_float(words_4[8] << 16), acc_4[0]);
                    acc_4[1] = __fmaf_rn(w_4[1], __uint_as_float(words_4[8] & 4294901760u), acc_4[1]);
                    acc_4[2] = __fmaf_rn(w_4[1], __uint_as_float(words_4[9] << 16), acc_4[2]);
                    acc_4[3] = __fmaf_rn(w_4[1], __uint_as_float(words_4[9] & 4294901760u), acc_4[3]);
                    acc_4[4] = __fmaf_rn(w_4[1], __uint_as_float(words_4[10] << 16), acc_4[4]);
                    acc_4[5] = __fmaf_rn(w_4[1], __uint_as_float(words_4[10] & 4294901760u), acc_4[5]);
                    acc_4[6] = __fmaf_rn(w_4[1], __uint_as_float(words_4[11] << 16), acc_4[6]);
                    acc_4[7] = __fmaf_rn(w_4[1], __uint_as_float(words_4[11] & 4294901760u), acc_4[7]);
                    acc_4[8] = __fmaf_rn(w_4[1], __uint_as_float(words_4[12] << 16), acc_4[8]);
                    acc_4[9] = __fmaf_rn(w_4[1], __uint_as_float(words_4[12] & 4294901760u), acc_4[9]);
                    acc_4[10] = __fmaf_rn(w_4[1], __uint_as_float(words_4[13] << 16), acc_4[10]);
                    acc_4[11] = __fmaf_rn(w_4[1], __uint_as_float(words_4[13] & 4294901760u), acc_4[11]);
                    acc_4[12] = __fmaf_rn(w_4[1], __uint_as_float(words_4[14] << 16), acc_4[12]);
                    acc_4[13] = __fmaf_rn(w_4[1], __uint_as_float(words_4[14] & 4294901760u), acc_4[13]);
                    acc_4[14] = __fmaf_rn(w_4[1], __uint_as_float(words_4[15] << 16), acc_4[14]);
                    acc_4[15] = __fmaf_rn(w_4[1], __uint_as_float(words_4[15] & 4294901760u), acc_4[15]);
                }
                alignas(8) unsigned int packed_o_4[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_4[_lp*2 + 0], acc_4[_lp*2+1 + 0]));
                    packed_o_4[_lp] = *(uint32_t*)&_bf2;
                }
                int head_4_1 = cta_rank % 2 * 64 + own_1 * 32 + lh_4;
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_4_1) * 512 + d0_1))[0] = reinterpret_cast<int4*>(packed_o_4)[0];
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_4_1) * 512 + d0_1 + 8))[0] = reinterpret_cast<int4*>(packed_o_4 + (4))[0];
            }
            int lh_5 = 8 + lane_row_1 / 32;
            lh_5 = (256 + lane_row_1) % 32;
            d0_1 = (256 + lane_row_1) / 32 * 16;
            if (lh_5 < heads_1) {
                alignas(8) float lse_5[2];
                lse_5[0] = recv_l[lh_5];
                lse_5[1] = recv_l[32 + lh_5];
                float m_5 = -CUDART_INF_F;
                m_5 = max_noftz(m_5, lse_5[0]);
                m_5 = max_noftz(m_5, lse_5[1]);
                alignas(8) float acc_5[16];
                acc_5[0] = 0.0f;
                acc_5[1] = 0.0f;
                acc_5[2] = 0.0f;
                acc_5[3] = 0.0f;
                acc_5[4] = 0.0f;
                acc_5[5] = 0.0f;
                acc_5[6] = 0.0f;
                acc_5[7] = 0.0f;
                acc_5[8] = 0.0f;
                acc_5[9] = 0.0f;
                acc_5[10] = 0.0f;
                acc_5[11] = 0.0f;
                acc_5[12] = 0.0f;
                acc_5[13] = 0.0f;
                acc_5[14] = 0.0f;
                acc_5[15] = 0.0f;
                if (m_5 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_5[16];
                    words_5[0] = 0;
                    words_5[1] = 0;
                    words_5[2] = 0;
                    words_5[3] = 0;
                    words_5[4] = 0;
                    words_5[5] = 0;
                    words_5[6] = 0;
                    words_5[7] = 0;
                    if (lse_5[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0_1 / 8 * 32 + lh_5) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_5[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0_1 / 8 + 1) * 32 + lh_5) * 16)));
                    }
                    words_5[8] = 0;
                    words_5[9] = 0;
                    words_5[10] = 0;
                    words_5[11] = 0;
                    words_5[12] = 0;
                    words_5[13] = 0;
                    words_5[14] = 0;
                    words_5[15] = 0;
                    if (lse_5[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_5[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8) * 32 + lh_5) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_5[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_5[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8 + 1) * 32 + lh_5) * 16)));
                    }
                    float den_5 = 0.0f;
                    float _sub_49;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_49) : "f"(lse_5[0]), "f"(m_5));
                    float _exp2_48 = approx_exp2_noftz(_sub_49);
                    float _add_47;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_47) : "f"(den_5), "f"(_exp2_48));
                    den_5 = _add_47;
                    float _sub_52;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_52) : "f"(lse_5[1]), "f"(m_5));
                    float _exp2_51 = approx_exp2_noftz(_sub_52);
                    float _add_50;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_50) : "f"(den_5), "f"(_exp2_51));
                    den_5 = _add_50;
                    alignas(8) float w_5[2];
                    float _sub_55;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_55) : "f"(lse_5[0]), "f"(m_5));
                    float _exp2_54 = approx_exp2_noftz(_sub_55);
                    float _fdiv_53 = __fdiv_rn(_exp2_54, den_5);
                    w_5[0] = _fdiv_53;
                    float _sub_58;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_58) : "f"(lse_5[1]), "f"(m_5));
                    float _exp2_57 = approx_exp2_noftz(_sub_58);
                    float _fdiv_56 = __fdiv_rn(_exp2_57, den_5);
                    w_5[1] = _fdiv_56;
                    acc_5[0] = __fmaf_rn(w_5[0], __uint_as_float(words_5[0] << 16), acc_5[0]);
                    acc_5[1] = __fmaf_rn(w_5[0], __uint_as_float(words_5[0] & 4294901760u), acc_5[1]);
                    acc_5[2] = __fmaf_rn(w_5[0], __uint_as_float(words_5[1] << 16), acc_5[2]);
                    acc_5[3] = __fmaf_rn(w_5[0], __uint_as_float(words_5[1] & 4294901760u), acc_5[3]);
                    acc_5[4] = __fmaf_rn(w_5[0], __uint_as_float(words_5[2] << 16), acc_5[4]);
                    acc_5[5] = __fmaf_rn(w_5[0], __uint_as_float(words_5[2] & 4294901760u), acc_5[5]);
                    acc_5[6] = __fmaf_rn(w_5[0], __uint_as_float(words_5[3] << 16), acc_5[6]);
                    acc_5[7] = __fmaf_rn(w_5[0], __uint_as_float(words_5[3] & 4294901760u), acc_5[7]);
                    acc_5[8] = __fmaf_rn(w_5[0], __uint_as_float(words_5[4] << 16), acc_5[8]);
                    acc_5[9] = __fmaf_rn(w_5[0], __uint_as_float(words_5[4] & 4294901760u), acc_5[9]);
                    acc_5[10] = __fmaf_rn(w_5[0], __uint_as_float(words_5[5] << 16), acc_5[10]);
                    acc_5[11] = __fmaf_rn(w_5[0], __uint_as_float(words_5[5] & 4294901760u), acc_5[11]);
                    acc_5[12] = __fmaf_rn(w_5[0], __uint_as_float(words_5[6] << 16), acc_5[12]);
                    acc_5[13] = __fmaf_rn(w_5[0], __uint_as_float(words_5[6] & 4294901760u), acc_5[13]);
                    acc_5[14] = __fmaf_rn(w_5[0], __uint_as_float(words_5[7] << 16), acc_5[14]);
                    acc_5[15] = __fmaf_rn(w_5[0], __uint_as_float(words_5[7] & 4294901760u), acc_5[15]);
                    acc_5[0] = __fmaf_rn(w_5[1], __uint_as_float(words_5[8] << 16), acc_5[0]);
                    acc_5[1] = __fmaf_rn(w_5[1], __uint_as_float(words_5[8] & 4294901760u), acc_5[1]);
                    acc_5[2] = __fmaf_rn(w_5[1], __uint_as_float(words_5[9] << 16), acc_5[2]);
                    acc_5[3] = __fmaf_rn(w_5[1], __uint_as_float(words_5[9] & 4294901760u), acc_5[3]);
                    acc_5[4] = __fmaf_rn(w_5[1], __uint_as_float(words_5[10] << 16), acc_5[4]);
                    acc_5[5] = __fmaf_rn(w_5[1], __uint_as_float(words_5[10] & 4294901760u), acc_5[5]);
                    acc_5[6] = __fmaf_rn(w_5[1], __uint_as_float(words_5[11] << 16), acc_5[6]);
                    acc_5[7] = __fmaf_rn(w_5[1], __uint_as_float(words_5[11] & 4294901760u), acc_5[7]);
                    acc_5[8] = __fmaf_rn(w_5[1], __uint_as_float(words_5[12] << 16), acc_5[8]);
                    acc_5[9] = __fmaf_rn(w_5[1], __uint_as_float(words_5[12] & 4294901760u), acc_5[9]);
                    acc_5[10] = __fmaf_rn(w_5[1], __uint_as_float(words_5[13] << 16), acc_5[10]);
                    acc_5[11] = __fmaf_rn(w_5[1], __uint_as_float(words_5[13] & 4294901760u), acc_5[11]);
                    acc_5[12] = __fmaf_rn(w_5[1], __uint_as_float(words_5[14] << 16), acc_5[12]);
                    acc_5[13] = __fmaf_rn(w_5[1], __uint_as_float(words_5[14] & 4294901760u), acc_5[13]);
                    acc_5[14] = __fmaf_rn(w_5[1], __uint_as_float(words_5[15] << 16), acc_5[14]);
                    acc_5[15] = __fmaf_rn(w_5[1], __uint_as_float(words_5[15] & 4294901760u), acc_5[15]);
                }
                alignas(8) unsigned int packed_o_5[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_5[_lp*2 + 0], acc_5[_lp*2+1 + 0]));
                    packed_o_5[_lp] = *(uint32_t*)&_bf2;
                }
                int head_5 = cta_rank % 2 * 64 + own_1 * 32 + lh_5;
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_5) * 512 + d0_1))[0] = reinterpret_cast<int4*>(packed_o_5)[0];
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_5) * 512 + d0_1 + 8))[0] = reinterpret_cast<int4*>(packed_o_5 + (4))[0];
            }
            int lh_6 = 16 + lane_row_1 / 32;
            lh_6 = (512 + lane_row_1) % 32;
            d0_1 = (512 + lane_row_1) / 32 * 16;
            if (lh_6 < heads_1) {
                alignas(8) float lse_6[2];
                lse_6[0] = recv_l[lh_6];
                lse_6[1] = recv_l[32 + lh_6];
                float m_6 = -CUDART_INF_F;
                m_6 = max_noftz(m_6, lse_6[0]);
                m_6 = max_noftz(m_6, lse_6[1]);
                alignas(8) float acc_6[16];
                acc_6[0] = 0.0f;
                acc_6[1] = 0.0f;
                acc_6[2] = 0.0f;
                acc_6[3] = 0.0f;
                acc_6[4] = 0.0f;
                acc_6[5] = 0.0f;
                acc_6[6] = 0.0f;
                acc_6[7] = 0.0f;
                acc_6[8] = 0.0f;
                acc_6[9] = 0.0f;
                acc_6[10] = 0.0f;
                acc_6[11] = 0.0f;
                acc_6[12] = 0.0f;
                acc_6[13] = 0.0f;
                acc_6[14] = 0.0f;
                acc_6[15] = 0.0f;
                if (m_6 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_6[16];
                    words_6[0] = 0;
                    words_6[1] = 0;
                    words_6[2] = 0;
                    words_6[3] = 0;
                    words_6[4] = 0;
                    words_6[5] = 0;
                    words_6[6] = 0;
                    words_6[7] = 0;
                    if (lse_6[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0_1 / 8 * 32 + lh_6) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_6[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0_1 / 8 + 1) * 32 + lh_6) * 16)));
                    }
                    words_6[8] = 0;
                    words_6[9] = 0;
                    words_6[10] = 0;
                    words_6[11] = 0;
                    words_6[12] = 0;
                    words_6[13] = 0;
                    words_6[14] = 0;
                    words_6[15] = 0;
                    if (lse_6[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_6[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8) * 32 + lh_6) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_6[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_6[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8 + 1) * 32 + lh_6) * 16)));
                    }
                    float den_6 = 0.0f;
                    float _sub_61;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_61) : "f"(lse_6[0]), "f"(m_6));
                    float _exp2_60 = approx_exp2_noftz(_sub_61);
                    float _add_59;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_59) : "f"(den_6), "f"(_exp2_60));
                    den_6 = _add_59;
                    float _sub_64;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_64) : "f"(lse_6[1]), "f"(m_6));
                    float _exp2_63 = approx_exp2_noftz(_sub_64);
                    float _add_62;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_62) : "f"(den_6), "f"(_exp2_63));
                    den_6 = _add_62;
                    alignas(8) float w_6[2];
                    float _sub_67;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_67) : "f"(lse_6[0]), "f"(m_6));
                    float _exp2_66 = approx_exp2_noftz(_sub_67);
                    float _fdiv_65 = __fdiv_rn(_exp2_66, den_6);
                    w_6[0] = _fdiv_65;
                    float _sub_70;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_70) : "f"(lse_6[1]), "f"(m_6));
                    float _exp2_69 = approx_exp2_noftz(_sub_70);
                    float _fdiv_68 = __fdiv_rn(_exp2_69, den_6);
                    w_6[1] = _fdiv_68;
                    acc_6[0] = __fmaf_rn(w_6[0], __uint_as_float(words_6[0] << 16), acc_6[0]);
                    acc_6[1] = __fmaf_rn(w_6[0], __uint_as_float(words_6[0] & 4294901760u), acc_6[1]);
                    acc_6[2] = __fmaf_rn(w_6[0], __uint_as_float(words_6[1] << 16), acc_6[2]);
                    acc_6[3] = __fmaf_rn(w_6[0], __uint_as_float(words_6[1] & 4294901760u), acc_6[3]);
                    acc_6[4] = __fmaf_rn(w_6[0], __uint_as_float(words_6[2] << 16), acc_6[4]);
                    acc_6[5] = __fmaf_rn(w_6[0], __uint_as_float(words_6[2] & 4294901760u), acc_6[5]);
                    acc_6[6] = __fmaf_rn(w_6[0], __uint_as_float(words_6[3] << 16), acc_6[6]);
                    acc_6[7] = __fmaf_rn(w_6[0], __uint_as_float(words_6[3] & 4294901760u), acc_6[7]);
                    acc_6[8] = __fmaf_rn(w_6[0], __uint_as_float(words_6[4] << 16), acc_6[8]);
                    acc_6[9] = __fmaf_rn(w_6[0], __uint_as_float(words_6[4] & 4294901760u), acc_6[9]);
                    acc_6[10] = __fmaf_rn(w_6[0], __uint_as_float(words_6[5] << 16), acc_6[10]);
                    acc_6[11] = __fmaf_rn(w_6[0], __uint_as_float(words_6[5] & 4294901760u), acc_6[11]);
                    acc_6[12] = __fmaf_rn(w_6[0], __uint_as_float(words_6[6] << 16), acc_6[12]);
                    acc_6[13] = __fmaf_rn(w_6[0], __uint_as_float(words_6[6] & 4294901760u), acc_6[13]);
                    acc_6[14] = __fmaf_rn(w_6[0], __uint_as_float(words_6[7] << 16), acc_6[14]);
                    acc_6[15] = __fmaf_rn(w_6[0], __uint_as_float(words_6[7] & 4294901760u), acc_6[15]);
                    acc_6[0] = __fmaf_rn(w_6[1], __uint_as_float(words_6[8] << 16), acc_6[0]);
                    acc_6[1] = __fmaf_rn(w_6[1], __uint_as_float(words_6[8] & 4294901760u), acc_6[1]);
                    acc_6[2] = __fmaf_rn(w_6[1], __uint_as_float(words_6[9] << 16), acc_6[2]);
                    acc_6[3] = __fmaf_rn(w_6[1], __uint_as_float(words_6[9] & 4294901760u), acc_6[3]);
                    acc_6[4] = __fmaf_rn(w_6[1], __uint_as_float(words_6[10] << 16), acc_6[4]);
                    acc_6[5] = __fmaf_rn(w_6[1], __uint_as_float(words_6[10] & 4294901760u), acc_6[5]);
                    acc_6[6] = __fmaf_rn(w_6[1], __uint_as_float(words_6[11] << 16), acc_6[6]);
                    acc_6[7] = __fmaf_rn(w_6[1], __uint_as_float(words_6[11] & 4294901760u), acc_6[7]);
                    acc_6[8] = __fmaf_rn(w_6[1], __uint_as_float(words_6[12] << 16), acc_6[8]);
                    acc_6[9] = __fmaf_rn(w_6[1], __uint_as_float(words_6[12] & 4294901760u), acc_6[9]);
                    acc_6[10] = __fmaf_rn(w_6[1], __uint_as_float(words_6[13] << 16), acc_6[10]);
                    acc_6[11] = __fmaf_rn(w_6[1], __uint_as_float(words_6[13] & 4294901760u), acc_6[11]);
                    acc_6[12] = __fmaf_rn(w_6[1], __uint_as_float(words_6[14] << 16), acc_6[12]);
                    acc_6[13] = __fmaf_rn(w_6[1], __uint_as_float(words_6[14] & 4294901760u), acc_6[13]);
                    acc_6[14] = __fmaf_rn(w_6[1], __uint_as_float(words_6[15] << 16), acc_6[14]);
                    acc_6[15] = __fmaf_rn(w_6[1], __uint_as_float(words_6[15] & 4294901760u), acc_6[15]);
                }
                alignas(8) unsigned int packed_o_6[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_6[_lp*2 + 0], acc_6[_lp*2+1 + 0]));
                    packed_o_6[_lp] = *(uint32_t*)&_bf2;
                }
                int head_6 = cta_rank % 2 * 64 + own_1 * 32 + lh_6;
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_6) * 512 + d0_1))[0] = reinterpret_cast<int4*>(packed_o_6)[0];
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_6) * 512 + d0_1 + 8))[0] = reinterpret_cast<int4*>(packed_o_6 + (4))[0];
            }
            int lh_7 = 24 + lane_row_1 / 32;
            lh_7 = (768 + lane_row_1) % 32;
            d0_1 = (768 + lane_row_1) / 32 * 16;
            if (lh_7 < heads_1) {
                alignas(8) float lse_7[2];
                lse_7[0] = recv_l[lh_7];
                lse_7[1] = recv_l[32 + lh_7];
                float m_7 = -CUDART_INF_F;
                m_7 = max_noftz(m_7, lse_7[0]);
                m_7 = max_noftz(m_7, lse_7[1]);
                alignas(8) float acc_7[16];
                acc_7[0] = 0.0f;
                acc_7[1] = 0.0f;
                acc_7[2] = 0.0f;
                acc_7[3] = 0.0f;
                acc_7[4] = 0.0f;
                acc_7[5] = 0.0f;
                acc_7[6] = 0.0f;
                acc_7[7] = 0.0f;
                acc_7[8] = 0.0f;
                acc_7[9] = 0.0f;
                acc_7[10] = 0.0f;
                acc_7[11] = 0.0f;
                acc_7[12] = 0.0f;
                acc_7[13] = 0.0f;
                acc_7[14] = 0.0f;
                acc_7[15] = 0.0f;
                if (m_7 != -CUDART_INF_F) {
                    alignas(8) unsigned int words_7[16];
                    words_7[0] = 0;
                    words_7[1] = 0;
                    words_7[2] = 0;
                    words_7[3] = 0;
                    words_7[4] = 0;
                    words_7[5] = 0;
                    words_7[6] = 0;
                    words_7[7] = 0;
                    if (lse_7[0] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(0) + 3]))
                            : "r"(recv_o_addr + (unsigned int)((d0_1 / 8 * 32 + lh_7) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_7[4])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(4) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(4) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(4) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((d0_1 / 8 + 1) * 32 + lh_7) * 16)));
                    }
                    words_7[8] = 0;
                    words_7[9] = 0;
                    words_7[10] = 0;
                    words_7[11] = 0;
                    words_7[12] = 0;
                    words_7[13] = 0;
                    words_7[14] = 0;
                    words_7[15] = 0;
                    if (lse_7[1] != -CUDART_INF_F) {
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_7[8])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(8) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(8) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(8) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8) * 32 + lh_7) * 16)));
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&words_7[12])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(12) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(12) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&words_7[(12) + 3]))
                            : "r"(recv_o_addr + (unsigned int)(((64 + d0_1 / 8 + 1) * 32 + lh_7) * 16)));
                    }
                    float den_7 = 0.0f;
                    float _sub_73;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_73) : "f"(lse_7[0]), "f"(m_7));
                    float _exp2_72 = approx_exp2_noftz(_sub_73);
                    float _add_71;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_71) : "f"(den_7), "f"(_exp2_72));
                    den_7 = _add_71;
                    float _sub_76;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_76) : "f"(lse_7[1]), "f"(m_7));
                    float _exp2_75 = approx_exp2_noftz(_sub_76);
                    float _add_74;
                    asm("add.rn.f32 %0, %1, %2;" : "=f"(_add_74) : "f"(den_7), "f"(_exp2_75));
                    den_7 = _add_74;
                    alignas(8) float w_7[2];
                    float _sub_79;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_79) : "f"(lse_7[0]), "f"(m_7));
                    float _exp2_78 = approx_exp2_noftz(_sub_79);
                    float _fdiv_77 = __fdiv_rn(_exp2_78, den_7);
                    w_7[0] = _fdiv_77;
                    float _sub_82;
                    asm("sub.rn.f32 %0, %1, %2;" : "=f"(_sub_82) : "f"(lse_7[1]), "f"(m_7));
                    float _exp2_81 = approx_exp2_noftz(_sub_82);
                    float _fdiv_80 = __fdiv_rn(_exp2_81, den_7);
                    w_7[1] = _fdiv_80;
                    acc_7[0] = __fmaf_rn(w_7[0], __uint_as_float(words_7[0] << 16), acc_7[0]);
                    acc_7[1] = __fmaf_rn(w_7[0], __uint_as_float(words_7[0] & 4294901760u), acc_7[1]);
                    acc_7[2] = __fmaf_rn(w_7[0], __uint_as_float(words_7[1] << 16), acc_7[2]);
                    acc_7[3] = __fmaf_rn(w_7[0], __uint_as_float(words_7[1] & 4294901760u), acc_7[3]);
                    acc_7[4] = __fmaf_rn(w_7[0], __uint_as_float(words_7[2] << 16), acc_7[4]);
                    acc_7[5] = __fmaf_rn(w_7[0], __uint_as_float(words_7[2] & 4294901760u), acc_7[5]);
                    acc_7[6] = __fmaf_rn(w_7[0], __uint_as_float(words_7[3] << 16), acc_7[6]);
                    acc_7[7] = __fmaf_rn(w_7[0], __uint_as_float(words_7[3] & 4294901760u), acc_7[7]);
                    acc_7[8] = __fmaf_rn(w_7[0], __uint_as_float(words_7[4] << 16), acc_7[8]);
                    acc_7[9] = __fmaf_rn(w_7[0], __uint_as_float(words_7[4] & 4294901760u), acc_7[9]);
                    acc_7[10] = __fmaf_rn(w_7[0], __uint_as_float(words_7[5] << 16), acc_7[10]);
                    acc_7[11] = __fmaf_rn(w_7[0], __uint_as_float(words_7[5] & 4294901760u), acc_7[11]);
                    acc_7[12] = __fmaf_rn(w_7[0], __uint_as_float(words_7[6] << 16), acc_7[12]);
                    acc_7[13] = __fmaf_rn(w_7[0], __uint_as_float(words_7[6] & 4294901760u), acc_7[13]);
                    acc_7[14] = __fmaf_rn(w_7[0], __uint_as_float(words_7[7] << 16), acc_7[14]);
                    acc_7[15] = __fmaf_rn(w_7[0], __uint_as_float(words_7[7] & 4294901760u), acc_7[15]);
                    acc_7[0] = __fmaf_rn(w_7[1], __uint_as_float(words_7[8] << 16), acc_7[0]);
                    acc_7[1] = __fmaf_rn(w_7[1], __uint_as_float(words_7[8] & 4294901760u), acc_7[1]);
                    acc_7[2] = __fmaf_rn(w_7[1], __uint_as_float(words_7[9] << 16), acc_7[2]);
                    acc_7[3] = __fmaf_rn(w_7[1], __uint_as_float(words_7[9] & 4294901760u), acc_7[3]);
                    acc_7[4] = __fmaf_rn(w_7[1], __uint_as_float(words_7[10] << 16), acc_7[4]);
                    acc_7[5] = __fmaf_rn(w_7[1], __uint_as_float(words_7[10] & 4294901760u), acc_7[5]);
                    acc_7[6] = __fmaf_rn(w_7[1], __uint_as_float(words_7[11] << 16), acc_7[6]);
                    acc_7[7] = __fmaf_rn(w_7[1], __uint_as_float(words_7[11] & 4294901760u), acc_7[7]);
                    acc_7[8] = __fmaf_rn(w_7[1], __uint_as_float(words_7[12] << 16), acc_7[8]);
                    acc_7[9] = __fmaf_rn(w_7[1], __uint_as_float(words_7[12] & 4294901760u), acc_7[9]);
                    acc_7[10] = __fmaf_rn(w_7[1], __uint_as_float(words_7[13] << 16), acc_7[10]);
                    acc_7[11] = __fmaf_rn(w_7[1], __uint_as_float(words_7[13] & 4294901760u), acc_7[11]);
                    acc_7[12] = __fmaf_rn(w_7[1], __uint_as_float(words_7[14] << 16), acc_7[12]);
                    acc_7[13] = __fmaf_rn(w_7[1], __uint_as_float(words_7[14] & 4294901760u), acc_7[13]);
                    acc_7[14] = __fmaf_rn(w_7[1], __uint_as_float(words_7[15] << 16), acc_7[14]);
                    acc_7[15] = __fmaf_rn(w_7[1], __uint_as_float(words_7[15] & 4294901760u), acc_7[15]);
                }
                alignas(8) unsigned int packed_o_7[8];
                #pragma unroll
                for (int _lp = 0; _lp < 8; _lp++) {
                    __nv_bfloat162 _bf2 = __float22bfloat162_rn(make_float2(acc_7[_lp*2 + 0], acc_7[_lp*2+1 + 0]));
                    packed_o_7[_lp] = *(uint32_t*)&_bf2;
                }
                int head_7 = cta_rank % 2 * 64 + own_1 * 32 + lh_7;
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_7) * 512 + d0_1))[0] = reinterpret_cast<int4*>(packed_o_7)[0];
                reinterpret_cast<int4*>(O + ((token_1 * 128 + head_7) * 512 + d0_1 + 8))[0] = reinterpret_cast<int4*>(packed_o_7 + (4))[0];
            }
        }
    }
    // ---- Role: mma_warp ----
    if (warp == 8) {
        { // mma_warp_main
            int item_2 = blockIdx.x / 2;
            int piece_item_2 = ((item_2 - num_whole) > (0) ? (item_2 - num_whole) : (0));
            int token_2 = ((item_2 < num_whole) ? item_2 : num_whole + piece_item_2 / num_splits);
            int split_2 = ((item_2 < num_whole) ? -1 : piece_item_2 % num_splits);
            int topk_tiles_2 = (topk + 127) / 128;
            int steps_2 = ((item_2 < num_whole) ? topk_tiles_2 : (topk_tiles_2 + num_splits - 1) / num_splits);
            int _max_0_2 = ((split_2) > (0) ? (split_2) : (0));
            int tile0_2 = _max_0_2 * steps_2;
            int request_2 = token_2 / seq_q;
            int _min_1_2 = ((seq_lens_kv[request_2] - (seq_q - 1 - (token_2 - request_2 * seq_q))) < (topk) ? (seq_lens_kv[request_2] - (seq_q - 1 - (token_2 - request_2 * seq_q))) : (topk));
            int valid_2 = ((_min_1_2) > (0) ? (_min_1_2) : (0));
            int _min_2_2 = (((valid_2 + 127) / 128 - tile0_2) < (steps_2) ? ((valid_2 + 127) / 128 - tile0_2) : (steps_2));
            int count_2 = ((_min_2_2) > (0) ? (_min_2_2) : (0));
            if ((cta_rank & 1) == 0) {
                if (elect_sync()) {
                    mbarrier_arrive_expect_tx(q_full_addr, 81920);
                }
                mbarrier_wait(q_full_addr, 0);
                #pragma unroll 1
                for (int step_2 = 0; step_2 < count_2 + 1; step_2++) {
                    if (step_2 < count_2) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(k_full_addr + ((int)((unsigned int)step_2 % 2)) * 8, 81920);
                        }
                        int _stage_k_full = (int)((unsigned int)step_2 % 2);
                        int _parity_k_full = (int)((unsigned int)step_2 / 2 % 2);
                        mbarrier_wait(k_full_addr + (_stage_k_full) * 8, _parity_k_full);
                        int _stage_s_empty = (int)((unsigned int)step_2 % 2);
                        int _parity_s_empty = (int)((unsigned int)step_2 / 2 % 2) ^ 1;
                        mbarrier_wait(s_empty_addr + (_stage_s_empty) * 8, _parity_s_empty);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_3 = elect_sync();
                        int _smem_desc_lo_4 = (((smem_q_addr) >> 4) & 0x7FFF) + (0) * 512;
                        int _smem_desc_lo_5 = (((smem_k_addr) >> 4) & 0x7FFF) + (step_2 % 2 * 5) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_4), "r"(_smem_desc_lo_5), "r"((tmem + (step_2 % 2 * 64))), "r"(0), "r"(_elected_3) : "memory");
                        int _smem_desc_lo_6 = (((smem_q_addr) >> 4) & 0x7FFF) + (1) * 512;
                        int _smem_desc_lo_7 = (((smem_k_addr) >> 4) & 0x7FFF) + (step_2 % 2 * 5 + 1) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_6), "r"(_smem_desc_lo_7), "r"((tmem + (step_2 % 2 * 64))), "r"(1), "r"(_elected_3) : "memory");
                        int _smem_desc_lo_8 = (((smem_q_addr) >> 4) & 0x7FFF) + (2) * 512;
                        int _smem_desc_lo_9 = (((smem_k_addr) >> 4) & 0x7FFF) + (step_2 % 2 * 5 + 2) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_8), "r"(_smem_desc_lo_9), "r"((tmem + (step_2 % 2 * 64))), "r"(1), "r"(_elected_3) : "memory");
                        int _smem_desc_lo_10 = (((smem_q_addr) >> 4) & 0x7FFF) + (3) * 512;
                        int _smem_desc_lo_11 = (((smem_k_addr) >> 4) & 0x7FFF) + (step_2 % 2 * 5 + 3) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_10), "r"(_smem_desc_lo_11), "r"((tmem + (step_2 % 2 * 64))), "r"(1), "r"(_elected_3) : "memory");
                        int _smem_desc_lo_12 = (((smem_q_addr) >> 4) & 0x7FFF) + (4) * 512;
                        int _smem_desc_lo_13 = (((smem_k_addr) >> 4) & 0x7FFF) + (step_2 % 2 * 5 + 4) * 512;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_12), "r"(_smem_desc_lo_13), "r"((tmem + (step_2 % 2 * 64))), "r"(1), "r"(_elected_3) : "memory");
                        tcgen05_commit_cg2_multicast_leader(s_full_addr + ((int)((unsigned int)step_2 % 2)) * 8, (uint16_t)(3 << cta_rank - cta_rank % 2), _elected_3);
                        tcgen05_commit_cg2_multicast_leader(k_empty_addr + ((int)((unsigned int)step_2 % 2)) * 8, (uint16_t)(3 << cta_rank - cta_rank % 2), _elected_3);
                    }
                    if (step_2 >= 1) {
                        if (elect_sync()) {
                            mbarrier_arrive_expect_tx(v_full_addr + ((int)((unsigned int)(step_2 - 1) % 2)) * 8, 65536);
                        }
                        int _stage_v_full = (int)((unsigned int)(step_2 - 1) % 2);
                        int _parity_v_full = (int)((unsigned int)(step_2 - 1) / 2 % 2);
                        mbarrier_wait(v_full_addr + (_stage_v_full) * 8, _parity_v_full);
                        int _stage_p_full = (int)((unsigned int)(step_2 - 1) % 2);
                        int _parity_p_full = (int)((unsigned int)(step_2 - 1) / 2 % 2);
                        mbarrier_wait(p_full_addr + (_stage_p_full) * 8, _parity_p_full);
                        int _parity_o_ready = (int)((unsigned int)step_2 % 2) ^ 1;
                        mbarrier_wait(o_ready_addr, _parity_o_ready);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_14 = elect_sync();
                        int _smem_desc_lo_15 = (((smem_p_addr) >> 4) & 0x7FFF) + ((step_2 - 1) % 2) * 512;
                        int _smem_desc_lo_16 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x4000000) + ((step_2 - 1) % 2 * 2) * 1024;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_15), "r"(_smem_desc_lo_16), "r"((tmem + (256))), "r"(((step_2 == 1) ? 0 : 1)), "r"(_elected_14) : "memory");
                        tcgen05_commit_cg2_multicast_leader(o_full_addr, (uint16_t)(3 << cta_rank - cta_rank % 2), _elected_14);
                        int _parity_o_ready_1 = (int)((unsigned int)step_2 % 2) ^ 1;
                        mbarrier_wait(o_ready_addr + 8, _parity_o_ready_1);
                        asm volatile("tcgen05.fence::after_thread_sync;");
                        uint32_t _elected_17 = elect_sync();
                        int _smem_desc_lo_18 = (((smem_p_addr) >> 4) & 0x7FFF) + ((step_2 - 1) % 2) * 512;
                        int _smem_desc_lo_19 = ((((smem_v_addr) >> 4) & 0x7FFF) | 0x4000000) + ((step_2 - 1) % 2 * 2 + 1) * 1024;
                        asm volatile(
                    "{\n\t"
                    ".reg .pred leader, p0, p1;\n\t"
                    ".reg .b32 adhi, bdhi, alo, blo, id, m0, m1, m2, m3, m4, m5, m6, m7;\n\t"
                    ".reg .b64 da, db;\n\t"
                    "setp.ne.b32 leader, %4, 0;\n\t"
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
                    :: "r"(_smem_desc_lo_18), "r"(_smem_desc_lo_19), "r"((tmem + (384))), "r"(((step_2 == 1) ? 0 : 1)), "r"(_elected_17) : "memory");
                        tcgen05_commit_cg2_multicast_leader(o_full_addr + 8, (uint16_t)(3 << cta_rank - cta_rank % 2), _elected_17);
                        uint32_t _elected_20 = elect_sync();
                        tcgen05_commit_cg2_multicast_leader(v_empty_addr + ((int)((unsigned int)(step_2 - 1) % 2)) * 8, (uint16_t)(3 << cta_rank - cta_rank % 2), _elected_20);
                        tcgen05_commit_cg2_multicast_leader(p_empty_addr + ((int)((unsigned int)(step_2 - 1) % 2)) * 8, (uint16_t)(3 << cta_rank - cta_rank % 2), _elected_20);
                    }
                }
            }
        }
    }
    // ---- Role: index_warp ----
    if (warp == 9) {
        { // index_warp_main
            int item_3 = blockIdx.x / 2;
            int piece_item_3 = ((item_3 - num_whole) > (0) ? (item_3 - num_whole) : (0));
            int token_3 = ((item_3 < num_whole) ? item_3 : num_whole + piece_item_3 / num_splits);
            int split_3 = ((item_3 < num_whole) ? -1 : piece_item_3 % num_splits);
            int topk_tiles_3 = (topk + 127) / 128;
            int steps_3 = ((item_3 < num_whole) ? topk_tiles_3 : (topk_tiles_3 + num_splits - 1) / num_splits);
            int _max_0_3 = ((split_3) > (0) ? (split_3) : (0));
            int tile0_3 = _max_0_3 * steps_3;
            int last_group = (topk - 1) / 4 * 4;
            int* row_ptr = indices + token_3 * index_stride;
            mbarrier_wait(index_empty_addr, 1);
            int col = (((tile0_3 + 0) * 128 + lane * 4) < (last_group) ? ((tile0_3 + 0) * 128 + lane * 4) : (last_group));
            asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                :: "r"(smem_index_addr + (unsigned int)(0 % 8 * 512 + lane * 16)), "l"(row_ptr + col));
            asm volatile(
                "{\n\t"
                "cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n\t"
                "}"
                :: "r"(index_full_addr) : "memory");
            mbarrier_arrive(index_full_addr);
            int request_3 = token_3 / seq_q;
            int _min_1_3 = ((seq_lens_kv[request_3] - (seq_q - 1 - (token_3 - request_3 * seq_q))) < (topk) ? (seq_lens_kv[request_3] - (seq_q - 1 - (token_3 - request_3 * seq_q))) : (topk));
            int valid_3 = ((_min_1_3) > (0) ? (_min_1_3) : (0));
            int _min_2_3 = (((valid_3 + 127) / 128 - tile0_3) < (steps_3) ? ((valid_3 + 127) / 128 - tile0_3) : (steps_3));
            int count_3 = ((_min_2_3) > (0) ? (_min_2_3) : (0));
            #pragma unroll 1
            for (int tile = 1; tile < count_3; tile++) {
                int _stage_index_empty = (int)((unsigned int)tile % 8);
                int _parity_index_empty = (int)((unsigned int)tile / 8 % 2) ^ 1;
                mbarrier_wait(index_empty_addr + (_stage_index_empty) * 8, _parity_index_empty);
                int col_0 = (((tile0_3 + tile) * 128 + lane * 4) < (last_group) ? ((tile0_3 + tile) * 128 + lane * 4) : (last_group));
                asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;"
                    :: "r"(smem_index_addr + (unsigned int)(tile % 8 * 512 + lane * 16)), "l"(row_ptr + col_0));
                asm volatile(
                    "{\n\t"
                    "cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n\t"
                    "}"
                    :: "r"(index_full_addr + ((int)((unsigned int)tile % 8)) * 8) : "memory");
                mbarrier_arrive(index_full_addr + ((int)((unsigned int)tile % 8)) * 8);
            }
        }
    }
    // ---- Role: load_warp ----
    if (warp >= 12 && warp <= 15) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
        { // load_warp_main
            const int load_rank = warp - 12;
            int item_4 = blockIdx.x / 2;
            int piece_item_4 = ((item_4 - num_whole) > (0) ? (item_4 - num_whole) : (0));
            int token_4 = ((item_4 < num_whole) ? item_4 : num_whole + piece_item_4 / num_splits);
            int split_4 = ((item_4 < num_whole) ? -1 : piece_item_4 % num_splits);
            int topk_tiles_4 = (topk + 127) / 128;
            int steps_4 = ((item_4 < num_whole) ? topk_tiles_4 : (topk_tiles_4 + num_splits - 1) / num_splits);
            int _max_0_4 = ((split_4) > (0) ? (split_4) : (0));
            int tile0_4 = _max_0_4 * steps_4;
            if (load_rank == 0) {
                if (elect_sync()) {
                    tma_2d_gmem2smem_cta2(smem_q_addr + 0, (&tmap_q), 0, token_4 * 128 + cta_rank % 2 * 64, ((q_full_addr) & 0xFEFFFFFF));
                    tma_2d_gmem2smem_cta2(smem_q_addr + 8192, (&tmap_q), 128, token_4 * 128 + cta_rank % 2 * 64, ((q_full_addr) & 0xFEFFFFFF));
                    tma_2d_gmem2smem_cta2(smem_q_addr + 16384, (&tmap_q), 256, token_4 * 128 + cta_rank % 2 * 64, ((q_full_addr) & 0xFEFFFFFF));
                    tma_2d_gmem2smem_cta2(smem_q_addr + 24576, (&tmap_q), 384, token_4 * 128 + cta_rank % 2 * 64, ((q_full_addr) & 0xFEFFFFFF));
                    tma_2d_gmem2smem_cta2(smem_q_addr + 32768, (&tmap_q), 512, token_4 * 128 + cta_rank % 2 * 64, ((q_full_addr) & 0xFEFFFFFF));
                }
            }
            int request_4 = token_4 / seq_q;
            int _min_1_4 = ((seq_lens_kv[request_4] - (seq_q - 1 - (token_4 - request_4 * seq_q))) < (topk) ? (seq_lens_kv[request_4] - (seq_q - 1 - (token_4 - request_4 * seq_q))) : (topk));
            int valid_4 = ((_min_1_4) > (0) ? (_min_1_4) : (0));
            int _min_2_4 = (((valid_4 + 127) / 128 - tile0_4) < (steps_4) ? ((valid_4 + 127) / 128 - tile0_4) : (steps_4));
            int count_4 = ((_min_2_4) > (0) ? (_min_2_4) : (0));
            if (count_4 == 0) {
                mbarrier_wait(index_full_addr, 0);
                mbarrier_arrive(index_empty_addr);
            }
            #pragma unroll 1
            for (int step_3 = 0; step_3 < count_4 + 1; step_3++) {
                if (step_3 < count_4) {
                    int _stage_index_full = (int)((unsigned int)step_3 % 8);
                    int _parity_index_full = (int)((unsigned int)step_3 / 8 % 2);
                    mbarrier_wait(index_full_addr + (_stage_index_full) * 8, _parity_index_full);
                    int _stage_k_empty = (int)((unsigned int)step_3 % 2);
                    int _parity_k_empty = (int)((unsigned int)step_3 / 2 % 2) ^ 1;
                    mbarrier_wait(k_empty_addr + (_stage_k_empty) * 8, _parity_k_empty);
                    if (elect_sync()) {
                        alignas(8) int k_rows_0[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&k_rows_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_0[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)(step_3 % 8 * 512 + (cta_rank % 2 * 64 + load_rank * 4) * 4)));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + load_rank * 512), (&tmap_kv), 0, k_rows_0[0], k_rows_0[1], k_rows_0[2], k_rows_0[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 8192 + load_rank * 512), (&tmap_kv), 128, k_rows_0[0], k_rows_0[1], k_rows_0[2], k_rows_0[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 16384 + load_rank * 512), (&tmap_kv), 256, k_rows_0[0], k_rows_0[1], k_rows_0[2], k_rows_0[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 24576 + load_rank * 512), (&tmap_kv), 384, k_rows_0[0], k_rows_0[1], k_rows_0[2], k_rows_0[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 32768 + load_rank * 512), (&tmap_kv), 512, k_rows_0[0], k_rows_0[1], k_rows_0[2], k_rows_0[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int k_rows_1[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&k_rows_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_1[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)(step_3 % 8 * 512 + (cta_rank % 2 * 64 + (load_rank + 4) * 4) * 4)));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + (load_rank + 4) * 512), (&tmap_kv), 0, k_rows_1[0], k_rows_1[1], k_rows_1[2], k_rows_1[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 8192 + (load_rank + 4) * 512), (&tmap_kv), 128, k_rows_1[0], k_rows_1[1], k_rows_1[2], k_rows_1[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 16384 + (load_rank + 4) * 512), (&tmap_kv), 256, k_rows_1[0], k_rows_1[1], k_rows_1[2], k_rows_1[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 24576 + (load_rank + 4) * 512), (&tmap_kv), 384, k_rows_1[0], k_rows_1[1], k_rows_1[2], k_rows_1[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 32768 + (load_rank + 4) * 512), (&tmap_kv), 512, k_rows_1[0], k_rows_1[1], k_rows_1[2], k_rows_1[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int k_rows_2[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&k_rows_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_2[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)(step_3 % 8 * 512 + (cta_rank % 2 * 64 + (load_rank + 8) * 4) * 4)));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + (load_rank + 8) * 512), (&tmap_kv), 0, k_rows_2[0], k_rows_2[1], k_rows_2[2], k_rows_2[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 8192 + (load_rank + 8) * 512), (&tmap_kv), 128, k_rows_2[0], k_rows_2[1], k_rows_2[2], k_rows_2[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 16384 + (load_rank + 8) * 512), (&tmap_kv), 256, k_rows_2[0], k_rows_2[1], k_rows_2[2], k_rows_2[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 24576 + (load_rank + 8) * 512), (&tmap_kv), 384, k_rows_2[0], k_rows_2[1], k_rows_2[2], k_rows_2[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 32768 + (load_rank + 8) * 512), (&tmap_kv), 512, k_rows_2[0], k_rows_2[1], k_rows_2[2], k_rows_2[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int k_rows_3[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&k_rows_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&k_rows_3[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)(step_3 % 8 * 512 + (cta_rank % 2 * 64 + (load_rank + 12) * 4) * 4)));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + (load_rank + 12) * 512), (&tmap_kv), 0, k_rows_3[0], k_rows_3[1], k_rows_3[2], k_rows_3[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 8192 + (load_rank + 12) * 512), (&tmap_kv), 128, k_rows_3[0], k_rows_3[1], k_rows_3[2], k_rows_3[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 16384 + (load_rank + 12) * 512), (&tmap_kv), 256, k_rows_3[0], k_rows_3[1], k_rows_3[2], k_rows_3[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 24576 + (load_rank + 12) * 512), (&tmap_kv), 384, k_rows_3[0], k_rows_3[1], k_rows_3[2], k_rows_3[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_k_addr + (unsigned int)(step_3 % 2 * 40960 + 32768 + (load_rank + 12) * 512), (&tmap_kv), 512, k_rows_3[0], k_rows_3[1], k_rows_3[2], k_rows_3[3], ((k_full_addr + ((int)((unsigned int)step_3 % 2)) * 8) & 0xFEFFFFFF));
                    }
                }
                if (step_3 >= 1) {
                    int _stage_index_full_1 = (int)((unsigned int)(step_3 - 1) % 8);
                    int _parity_index_full_1 = (int)((unsigned int)(step_3 - 1) / 8 % 2);
                    mbarrier_wait(index_full_addr + (_stage_index_full_1) * 8, _parity_index_full_1);
                    int _stage_v_empty = (int)((unsigned int)(step_3 - 1) % 2);
                    int _parity_v_empty = (int)((unsigned int)(step_3 - 1) / 2 % 2) ^ 1;
                    mbarrier_wait(v_empty_addr + (_stage_v_empty) * 8, _parity_v_empty);
                    if (elect_sync()) {
                        alignas(8) int v_rows_0[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_0[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_0[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_0[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_0[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + load_rank * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + load_rank * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_0[0], v_rows_0[1], v_rows_0[2], v_rows_0[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + load_rank * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_0[0], v_rows_0[1], v_rows_0[2], v_rows_0[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_1[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_1[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_1[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_1[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_1[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 4) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 4) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_1[0], v_rows_1[1], v_rows_1[2], v_rows_1[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 4) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_1[0], v_rows_1[1], v_rows_1[2], v_rows_1[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_2[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_2[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_2[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_2[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_2[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 8) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 8) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_2[0], v_rows_2[1], v_rows_2[2], v_rows_2[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 8) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_2[0], v_rows_2[1], v_rows_2[2], v_rows_2[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_3[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_3[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_3[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_3[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_3[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 12) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 12) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_3[0], v_rows_3[1], v_rows_3[2], v_rows_3[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 12) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_3[0], v_rows_3[1], v_rows_3[2], v_rows_3[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_4[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_4[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_4[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_4[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_4[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 16) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 16) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_4[0], v_rows_4[1], v_rows_4[2], v_rows_4[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 16) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_4[0], v_rows_4[1], v_rows_4[2], v_rows_4[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_5[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_5[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_5[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_5[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_5[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 20) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 20) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_5[0], v_rows_5[1], v_rows_5[2], v_rows_5[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 20) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_5[0], v_rows_5[1], v_rows_5[2], v_rows_5[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_6[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_6[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_6[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_6[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_6[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 24) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 24) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_6[0], v_rows_6[1], v_rows_6[2], v_rows_6[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 24) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_6[0], v_rows_6[1], v_rows_6[2], v_rows_6[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        alignas(8) int v_rows_7[4];
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
                            : "=r"(*reinterpret_cast<uint32_t*>(&v_rows_7[0])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_7[(0) + 1])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_7[(0) + 2])), "=r"(*reinterpret_cast<uint32_t*>(&v_rows_7[(0) + 3]))
                            : "r"(smem_index_addr + (unsigned int)((step_3 - 1) % 8 * 512 + (load_rank + 28) * 16)));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + (load_rank + 28) * 512), (&tmap_kv), 0 + cta_rank % 2 * 128 + 0, v_rows_7[0], v_rows_7[1], v_rows_7[2], v_rows_7[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                        tma_gather4_gmem2smem_cta2(smem_v_addr + (unsigned int)((step_3 - 1) % 2 * 32768 + 16384 + (load_rank + 28) * 512), (&tmap_kv), 256 + cta_rank % 2 * 128 + 0, v_rows_7[0], v_rows_7[1], v_rows_7[2], v_rows_7[3], ((v_full_addr + ((int)((unsigned int)(step_3 - 1) % 2)) * 8) & 0xFEFFFFFF));
                    }
                    mbarrier_arrive(index_empty_addr + ((int)((unsigned int)(step_3 - 1) % 8)) * 8);
                }
            }
        }
    }

    // Kernel teardown ops
    asm volatile("tcgen05.fence::before_thread_sync;");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;");
    if (warp == 0) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" :: "r"(0), "r"(512));
    }

    // Cleanup
}

} // extern "C"
